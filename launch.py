"""
launch.py – Core llama-server process management.

Reuses the same launch logic as start-qwen36-server.bat and
start-qwen-server.ps1: find llama_server, validate CUDA DLLs,
list devices, then start / stop the process.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from file_tail import rotate_log, tail_lines

_SPLIT_GGUF_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE,
)

# Keep this many rotated llama-server.log.N backups alongside the live log.
_LOG_ROTATE_KEEP = 2

# Health probe results are shared between the background checker and get_status().
# The UI polls /api/status every few seconds; without this cache a stalled
# llama-server would make every status call block for the full probe timeout.
_HEALTH_CACHE_TTL = 3.0
_health_lock = threading.Lock()
_health_cached_ok: bool = False
_health_cached_at: Optional[float] = None

# llama-server --version spawns an exe and costs ~1s; key on the resolved bin path.
_build_number_cache: Dict[str, Optional[int]] = {}

# ─────────────────── globals ───────────────────
_server_process: Optional[subprocess.Popen] = None
_server_pid: Optional[int] = None
_log_path: Optional[str] = None
_log_lock = threading.Lock()
_log_file_handle: Optional[Any] = None
_public_port: int = 18791  # client-facing API port (proxy)
_internal_port: int = 18792  # llama-server listen port (public + 1)
_proxy_bind: str = "0.0.0.0"  # proxy listen address from last start
_profile: Dict[str, Any] = {}  # last known profile
_profile_key: str = ""  # profiles.json key, e.g. qwen38-27B
_api_key: str = ""
_last_argv: List[str] = []
_last_llama_bin: str = ""
_active_ctx: int = 0  # last start -c value
_planned_ctx: int = 0  # last build_argv -c (preview or start)

# Back-compat alias used by server config endpoint
_port = _public_port


# ─────────────────── helpers ───────────────────
def _find_llama_bin(root: str, candidate_dir: str) -> str:
    """Resolve llama-server.exe from a candidate directory relative to *root*."""
    candidate = str(Path(root) / candidate_dir)
    if os.path.exists(os.path.join(candidate, "llama-server.exe")):
        return candidate
    return ""


def resolve_bin_path(root: str, preferred: str = "llama.cpp-bin") -> str:
    """Return the first existing llama-server binary path."""
    candidates = [
        preferred,
        "llama.cpp\\build\\bin\\Release",
        "llama.cpp\\build\\bin",
    ]
    for dir_ in candidates:
        path = _find_llama_bin(root, dir_)
        if path:
            return path
    return ""


def _gguf_name_excluded(name: str, exclude_patterns: List[str]) -> bool:
    """True if *name* matches any exclude substring (case-insensitive)."""
    nlow = name.lower()
    return any(ep.lower() in nlow for ep in exclude_patterns)


def is_primary_gguf_entry(path: Path) -> bool:
    """Split models: only the ``00001-of-N`` shard is passed to ``-m``."""
    m = _SPLIT_GGUF_RE.match(path.name)
    if not m:
        return True
    return int(m.group("idx")) == 1


def resolve_default_profile_key(profiles_data: Dict[str, Any]) -> str:
    """Pick UI default profile: explicit ``default_profile``, else Qwen4, else first."""
    profiles = profiles_data.get("profiles") or {}
    if not profiles:
        return ""
    explicit = profiles_data.get("default_profile")
    if explicit and explicit in profiles:
        return str(explicit)
    for key, prof in profiles.items():
        name = str(prof.get("name", "")).lower()
        if key.lower().startswith("qwen4") or "qwen4" in name:
            return key
    return next(iter(profiles))


def parse_ctx_from_argv(argv: List[str]) -> int:
    """Read ``-c`` / context size from a llama-server argv list."""
    for i, arg in enumerate(argv):
        if arg == "-c" and i + 1 < len(argv):
            try:
                return int(argv[i + 1])
            except (TypeError, ValueError):
                return 0
    return 0


def get_active_ctx() -> int:
    """Context window (``-c``): running server, else last argv / planned preview."""
    if is_running() and _active_ctx > 0:
        return _active_ctx
    if _active_ctx > 0:
        return _active_ctx
    if _planned_ctx > 0:
        return _planned_ctx
    if _last_argv:
        return parse_ctx_from_argv(_last_argv)
    return 0


def missing_gguf_split_shards(gguf_path: str) -> List[str]:
    """Return filenames of missing shards for a split GGUF (empty if single-file or complete)."""
    path = Path(gguf_path)
    m = _SPLIT_GGUF_RE.match(path.name)
    if not m:
        return []
    prefix = m.group("prefix")
    total = int(m.group("total"))
    if total <= 1:
        return []
    missing: List[str] = []
    for i in range(1, total + 1):
        part = f"{prefix}-{i:05d}-of-{total:05d}.gguf"
        if not (path.parent / part).is_file():
            missing.append(part)
    return missing


def describe_gguf_readiness(gguf_path: str) -> Optional[str]:
    """None if the file is loadable; otherwise a short explanation for the UI/API."""
    if not gguf_path:
        return "未指定 GGUF 文件"
    if not os.path.isfile(gguf_path):
        return f"GGUF 文件不存在: {gguf_path}"
    missing = missing_gguf_split_shards(gguf_path)
    if missing:
        return (
            f"分片模型不完整，缺少 {', '.join(missing)}。"
            f"请将全部 *.gguf 分片放在同一目录: {Path(gguf_path).parent}"
        )
    return None


def gguf_warnings_for_paths(paths: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in paths:
        msg = describe_gguf_readiness(p)
        if msg:
            out[str(p)] = msg
    return out


MIN_LLAMA_BUILD_QWEN4 = 12969

_LLAMA_FAILURE_GENERIC = (
    "exiting due to model loading error",
    "operator(): cleaning up before exit",
    "llama_model_load_from_file_impl: failed to load model",
    "srv    load_model: failed to load model,",
)


def _append_llama_upgrade_hint(msg: str) -> str:
    low = msg.lower()
    if "pre-tokenizer type: 'qwen4'" in low or 'pre-tokenizer type: "qwen4"' in low:
        return (
            f"{msg}。当前 llama.cpp 过旧：Qwen4 需要 build ≥ {MIN_LLAMA_BUILD_QWEN4}（建议 b12977）。"
            "请从 https://github.com/ggml-org/llama.cpp/releases 下载 Windows CUDA 12 预编译包，"
            "整目录替换 llama.cpp-bin（exe 与 DLL 必须同一次构建）。"
        )
    if "unknown model architecture: 'qwen4" in low:
        return (
            f"{msg}。请升级 llama.cpp（Qwen4 建议 build ≥ {MIN_LLAMA_BUILD_QWEN4}）。"
        )
    return msg


def summarize_llama_failure(n_lines: int = 60) -> str:
    """Last meaningful error line from llama-server.log after a failed start."""
    lines = get_logs(n_lines)
    if not lines:
        return ""
    candidates: List[str] = []
    for raw in reversed(lines):
        line = raw.rstrip()
        if " E " not in line:
            continue
        msg = line.partition(" E ")[2].strip()
        low = msg.lower()
        if any(g in msg for g in _LLAMA_FAILURE_GENERIC) and "unknown" not in low:
            continue
        candidates.append(msg)
    if candidates:
        return _append_llama_upgrade_hint(candidates[0])[:1200]
    for raw in reversed(lines):
        line = raw.rstrip()
        low = line.lower()
        if "error" in low or "failed" in low:
            return _append_llama_upgrade_hint(line.strip())[:1200]
    return _append_llama_upgrade_hint(lines[-1].rstrip())[:1200]


def read_llama_build_number(bin_path: str) -> Optional[int]:
    """Build number of the llama-server in *bin_path*, cached per absolute path.

    Spawning the exe to read --version takes about a second, and this runs on
    every start for Qwen4 profiles, so the result is memoized for the process.
    """
    key = os.path.abspath(bin_path) if bin_path else ""
    if not key:
        return None
    if key in _build_number_cache:
        return _build_number_cache[key]

    exe = os.path.join(bin_path, "llama-server.exe")
    if not os.path.isfile(exe):
        _build_number_cache[key] = None
        return None
    try:
        result = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            cwd=bin_path,
        )
        out = (result.stdout or "") + (result.stderr or "")
        m = re.search(r"build\s+(\d+)", out, re.I)
        build = int(m.group(1)) if m else None
    except Exception:
        build = None
    _build_number_cache[key] = build
    return build


def profile_requires_qwen4_llama(profile_key: str, profile: Dict[str, Any]) -> bool:
    key = (profile_key or "").lower()
    name = str(profile.get("name", "")).lower()
    return key.startswith("qwen4") or "qwen4" in name


def llama_too_old_for_profile(
    root: str,
    profile: Dict[str, Any],
    profile_key: str,
    overrides: Optional[Dict[str, Any]],
) -> Optional[str]:
    if not profile_requires_qwen4_llama(profile_key, profile):
        return None
    ov = overrides or {}
    defaults = profile.get("defaults") or {}
    bin_rel = ov.get("llama_bin", defaults.get("llama_bin", "llama.cpp-bin"))
    bin_path = resolve_bin_path(root, str(bin_rel))
    if not bin_path:
        return None
    build = read_llama_build_number(bin_path)
    if build is None:
        return None
    if build < MIN_LLAMA_BUILD_QWEN4:
        return (
            f"当前 llama-server 为 build {build}，无法加载 Qwen4（需要 build ≥ {MIN_LLAMA_BUILD_QWEN4}，建议 b12977）。"
            "请从 https://github.com/ggml-org/llama.cpp/releases 下载 Windows CUDA 12 预编译包，"
            "整目录替换 llama.cpp-bin。"
        )
    return None


def find_gguf(
    model_dir: str,
    patterns: List[str],
    exclude_patterns: List[str],
    root: str,
) -> Optional[str]:
    """Find the first matching GGUF in *model_dir* (absolute paths)."""
    full_dir = os.path.join(root, model_dir)
    if not os.path.isdir(full_dir):
        if os.path.isdir(model_dir):
            full_dir = model_dir
        else:
            return None

    def _ok(path: Path) -> bool:
        if _gguf_name_excluded(path.name, exclude_patterns):
            return False
        if not is_primary_gguf_entry(path):
            return False
        return describe_gguf_readiness(str(path)) is None

    if patterns:
        for pat in patterns:
            matches = list(Path(full_dir).glob(pat))
            for m in matches:
                if _ok(m):
                    return str(m)

    for m in Path(full_dir).glob("*.gguf"):
        if _ok(m):
            return str(m)
    return None


def list_ggufs(
    model_dir: str,
    patterns: List[str],
    exclude_patterns: List[str],
    root: str,
) -> List[str]:
    """List all matching GGUF files."""
    full_dir = os.path.join(root, model_dir)
    if not os.path.isdir(full_dir):
        if os.path.isdir(model_dir):
            full_dir = model_dir
        else:
            return []

    results = []
    if patterns:
        for pat in patterns:
            results.extend(list(Path(full_dir).glob(pat)))
    results.extend(list(Path(full_dir).glob("*.gguf")))

    seen = set()
    unique = []
    for m in results:
        if _gguf_name_excluded(m.name, exclude_patterns):
            continue
        if not is_primary_gguf_entry(m):
            continue
        if str(m) not in seen:
            seen.add(str(m))
            unique.append(str(m))
    return sorted(unique, key=lambda p: Path(p).name.lower())


def list_mmprojs(
    model_dir: str,
    patterns: List[str],
    prefer_names: List[str],
    root: str,
) -> List[str]:
    """List mmproj GGUF files in *model_dir*, preferred names first."""
    full_dir = os.path.join(root, model_dir)
    if not os.path.isdir(full_dir):
        if os.path.isdir(model_dir):
            full_dir = model_dir
        else:
            return []

    found: List[str] = []
    pats = patterns or ["mmproj*.gguf"]
    for pat in pats:
        found.extend(str(p) for p in Path(full_dir).glob(pat))

    seen = set()
    unique: List[str] = []
    for path in found:
        if path not in seen:
            seen.add(path)
            unique.append(path)

    if not prefer_names:
        return sorted(unique, key=lambda p: Path(p).name.lower())

    by_name = {Path(p).name: p for p in unique}
    ordered: List[str] = []
    for name in prefer_names:
        if name in by_name and by_name[name] not in ordered:
            ordered.append(by_name[name])
    for p in sorted(unique, key=lambda x: Path(x).name.lower()):
        if p not in ordered:
            ordered.append(p)
    return ordered


# ─────────────────── checks ───────────────────
def check_cuda_dll(llama_bin: str) -> bool:
    """Check that CUDA 12 runtime DLLs are present."""
    required = ["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"]
    for dll in required:
        if not os.path.exists(os.path.join(llama_bin, dll)):
            return False
    return True


def check_cuda_device(llama_bin: str) -> Tuple[bool, str]:
    """Run llama-server --list-devices and check for CUDA0.
    
    Returns (success, output_string).
    """
    try:
        exe = os.path.join(llama_bin, "llama-server.exe")
        result = subprocess.run(
            [exe, "--list-devices"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = result.stdout + result.stderr
        return ("CUDA0" in output, output)
    except Exception as e:
        return False, str(e)


def is_running() -> bool:
    """Return True if a llama-server process we launched is still alive."""
    if _server_pid is None:
        return False
    try:
        return _server_process.poll() is None
    except Exception:
        return False


def is_port_in_use(port: int) -> bool:
    """Check if *port* is already bound on this system."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.settimeout(1)
            s.connect(("127.0.0.1", port))
            return True
        except OSError:
            return False


# ─────────────────── argv builder ───────────────────
def build_argv(
    root: str,
    profile: Dict[str, Any],
    gguf: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], str]:
    """Build the command-line argv for llama-server.exe.

    Returns (argv_list, llama_bin_path).
    """
    defaults = profile["defaults"]
    flags = profile["flags"]
    ov = overrides or {}

    bin_rel = ov.get("llama_bin", defaults.get("llama_bin", "llama.cpp-bin"))
    llama_bin = resolve_bin_path(root, bin_rel)
    if not llama_bin:
        raise FileNotFoundError("llama-server.exe not found in any candidate path")

    public_port = int(ov.get("port", defaults["port"]))
    internal_port = public_port + 1
    ctx = ov.get("ctx", defaults["ctx"])
    ctk = ov.get("cache_type_k", defaults["cache_type_k"])
    ctv = ov.get("cache_type_v", defaults["cache_type_v"])
    batch = ov.get("batch_size", defaults["batch_size"])
    ubatch = ov.get("ubatch_size", defaults["ubatch_size"])
    api_key = ov.get("api_key", defaults["api_key"])
    temp = ov.get("temp", flags["temp"])
    top_p = ov.get("top_p", flags["top_p"])
    top_k = ov.get("top_k", flags["top_k"])
    min_p = ov.get("min_p", flags["min_p"])
    timeout = flags.get("timeout", 7200)

    n_gpu_layers = ov.get("n_gpu_layers", defaults.get("n_gpu_layers", flags.get("n_gpu_layers", "all")))
    if n_gpu_layers is None or str(n_gpu_layers).strip() == "":
        n_gpu_layers = "all"
    else:
        n_gpu_layers = str(n_gpu_layers).strip()

    device = flags.get("device", "CUDA0")
    parallel = int(ov.get("parallel", defaults.get("parallel", flags.get("parallel", 1))))
    fit = str(ov.get("fit", flags.get("fit", "off")))
    reasoning = flags.get("reasoning")

    enable_mmproj = ov.get("enable_mmproj", defaults.get("enable_mmproj", False))
    mmproj_path = ov.get("mmproj") or defaults.get("mmproj")
    if enable_mmproj:
        if not mmproj_path or not os.path.isfile(mmproj_path):
            raise FileNotFoundError("Vision enabled but mmproj file not found")
        mmproj_path = str(mmproj_path)

    argv: List[str] = [
        os.path.join(llama_bin, "llama-server.exe"),
        "-m", gguf,
        "--device", str(device),
        "--n-gpu-layers", n_gpu_layers,
        "-c", str(ctx),
        "-b", str(batch),
        "-ub", str(ubatch),
        "--parallel", str(parallel),
    ]

    if flags.get("kv_unified"):
        argv.append("--kv-unified")
    if flags.get("cont_batching"):
        argv.append("--cont-batching")
    flash_attn = flags.get("flash_attn")
    if flash_attn:
        # llama-server requires on|off|auto; bare --flash-attn would consume the next flag as its value
        fa_val = flash_attn if isinstance(flash_attn, str) else "on"
        argv.extend(["--flash-attn", fa_val])
    if flags.get("jinja"):
        argv.append("--jinja")

    if enable_mmproj and mmproj_path:
        argv.extend(["--mmproj", mmproj_path])
        image_min = ov.get("image_min_tokens", flags.get("image_min_tokens"))
        if image_min:
            argv.extend(["--image-min-tokens", str(image_min)])

    engram_offload = ov.get(
        "enable_engram_offload",
        defaults.get("enable_engram_offload", False),
    )
    if engram_offload:
        load_mode = ov.get("load_mode") or flags.get("load_mode") or defaults.get("load_mode")
        if load_mode:
            argv.extend(["--load-mode", str(load_mode)])
        lazy_mode = ov.get("lazy_mode") or flags.get("lazy_mode") or defaults.get("lazy_mode")
        if lazy_mode:
            argv.extend(["--lazy-mode", str(lazy_mode)])
        offloads = ov.get("tensor_offload")
        if offloads is None:
            offloads = flags.get("tensor_offload") or defaults.get("tensor_offload") or []
        if isinstance(offloads, str):
            offloads = [offloads]
        for spec in offloads:
            if spec:
                argv.extend(["-ot", str(spec)])

    if reasoning and reasoning != "off":
        argv.extend(["--reasoning", str(reasoning)])

    argv.extend([
        "--cache-type-k", str(ctk),
        "--cache-type-v", str(ctv),
        "--fit", str(fit),
        "--host", "127.0.0.1",
        "--port", str(internal_port),
        "--api-key", str(api_key),
        "--timeout", str(timeout),
        "--temp", str(temp),
        "--top-p", str(top_p),
        "--top-k", str(top_k),
        "--min-p", str(min_p),
    ])

    global _planned_ctx
    try:
        _planned_ctx = int(ctx)
    except (TypeError, ValueError):
        _planned_ctx = 0

    return argv, llama_bin


def argv_to_cmdline(argv: List[str]) -> str:
    """Format argv for copy-paste into a shell (Windows cmd uses list2cmdline)."""
    if not argv:
        return ""
    if os.name == "nt":
        return subprocess.list2cmdline(argv)
    import shlex

    return shlex.join(argv)


def path_setup_for_bin(llama_bin: str) -> str:
    """Prefix so CUDA DLLs next to llama-server.exe are found when run manually."""
    if not llama_bin:
        return ""
    if os.name == "nt":
        return f'set "PATH={llama_bin};%PATH%"'
    return f'export PATH="{llama_bin}:$PATH"'


def _commands_from_argv(argv: List[str], llama_bin: str) -> Dict[str, Any]:
    cmdline = argv_to_cmdline(argv)
    path_setup = path_setup_for_bin(llama_bin)
    full = f"{path_setup} && {cmdline}" if path_setup and cmdline else cmdline
    return {
        "argv": list(argv),
        "llama_command": cmdline,
        "path_command": path_setup,
        "full_command": full,
        "llama_bin": llama_bin,
    }


def get_launch_commands() -> Dict[str, Any]:
    """Return last llama-server command used by the panel (empty if not started)."""
    if not _last_argv:
        return {}
    return _commands_from_argv(_last_argv, _last_llama_bin)


def preview_launch_commands(
    root: str,
    profile: Dict[str, Any],
    gguf: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the llama-server command from current form state without starting it.

    Lets the UI show the exact command before the user presses start.
    Returns an empty dict when the command cannot be built (missing bin/GGUF etc.).
    """
    try:
        argv, llama_bin = build_argv(root, profile, gguf, overrides)
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return {}
    if not argv:
        return {}
    return _commands_from_argv(argv, llama_bin)


# ─────────────────── start / stop ───────────────────
def start(
    root: str,
    profile: Dict[str, Any],
    gguf: str,
    overrides: Optional[Dict[str, Any]] = None,
    profile_key: str = "",
) -> Dict[str, Any]:
    """Start llama-server and return status dict."""
    global _server_process, _server_pid, _log_path, _public_port, _internal_port
    global _proxy_bind, _profile, _profile_key, _api_key, _log_file_handle, _port
    global _last_argv, _last_llama_bin, _active_ctx

    if is_running():
        return {"ok": False, "error": "Already running"}

    try:
        argv, llama_bin = build_argv(root, profile, gguf, overrides)
    except FileNotFoundError as e:
        return {"ok": False, "error": str(e)}

    _last_argv = list(argv)
    _last_llama_bin = llama_bin
    _active_ctx = parse_ctx_from_argv(argv)

    if not check_cuda_dll(llama_bin):
        return {"ok": False, "error": "CUDA 12 runtime DLL missing (cudart64_12.dll / cublas64_12.dll / cublasLt64_12.dll)"}

    cuda_ok, cuda_output = check_cuda_device(llama_bin)
    if not cuda_ok:
        return {"ok": False, "error": "No CUDA0 device detected. Output: " + cuda_output[:200]}

    ov = overrides or {}
    _public_port = int(ov.get("port", profile["defaults"]["port"]))
    _internal_port = _public_port + 1
    _proxy_bind = str(ov.get("bind", profile["defaults"]["bind"]))
    _port = _public_port
    _api_key = ov.get("api_key", profile["defaults"]["api_key"])

    # Build env with llama_bin in PATH
    env = os.environ.copy()
    bin_path_dir = llama_bin  # already absolute
    env["PATH"] = bin_path_dir + ";" + env["PATH"]

    # Log path
    log_dir = os.path.join(os.path.dirname(__file__))
    os.makedirs(log_dir, exist_ok=True)
    _log_path = os.path.join(log_dir, "llama-server.log")

    # Prefer rotating the previous session's log; the child must not inherit a
    # handle on a file we still need to rename (Windows blocks that). When a
    # previous llama-server is somehow still holding the file, rotation fails and
    # we fall back to truncating so startup is not blocked.
    if not rotate_log(_log_path, keep=_LOG_ROTATE_KEEP):
        try:
            with open(_log_path, "w", encoding="utf-8") as f:
                f.write("")
        except OSError:
            pass

    _profile = profile
    _profile_key = profile_key or ""
    _reset_health_cache()

    try:
        _log_file_handle = open(_log_path, "w", encoding="utf-8", buffering=1)
        _server_process = subprocess.Popen(
            argv,
            stdout=_log_file_handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        _server_pid = _server_process.pid

        threading.Thread(target=_health_checker, daemon=True).start()

        return {
            "ok": True,
            "pid": _server_pid,
            "log": _log_path,
            "port": _public_port,
            "public_port": _public_port,
            "internal_port": _internal_port,
        }

    except Exception as e:
        _close_log_file_handle()
        return {"ok": False, "error": str(e)}


def _close_log_file_handle() -> None:
    global _log_file_handle
    if _log_file_handle:
        try:
            _log_file_handle.flush()
            _log_file_handle.close()
        except Exception:
            pass
        _log_file_handle = None


def _health_request(url: str) -> bool:
    import urllib.request
    try:
        req = urllib.request.Request(url)
        if _api_key:
            req.add_header("Authorization", f"Bearer {_api_key}")
        resp = urllib.request.urlopen(req, timeout=2)
        return resp.status == 200
    except Exception:
        return False


def _record_health(healthy: bool) -> None:
    """Store the latest health probe result for get_status() to reuse."""
    global _health_cached_ok, _health_cached_at
    with _health_lock:
        _health_cached_ok = healthy
        _health_cached_at = time.monotonic()


def _cached_health(max_age_sec: float = _HEALTH_CACHE_TTL):
    """Return (known, healthy) from the cache if fresh enough; else (False, ...)."""
    with _health_lock:
        if _health_cached_at is None:
            return False, False
        age = time.monotonic() - _health_cached_at
        if age > max_age_sec:
            return False, _health_cached_ok
        return True, _health_cached_ok


def _health_checker():
    """Poll llama-server /v1/models every 3 seconds."""
    url = f"http://127.0.0.1:{_internal_port}/v1/models"
    for _ in range(200):  # max ~10 minutes
        time.sleep(3)
        if not is_running():
            break
        _record_health(_health_request(url))


def _reset_health_cache() -> None:
    global _health_cached_ok, _health_cached_at
    with _health_lock:
        _health_cached_ok = False
        _health_cached_at = None


def stop() -> Dict[str, Any]:
    """Stop the running llama-server process."""
    global _server_process, _server_pid, _last_argv, _last_llama_bin, _active_ctx

    pid = _server_pid
    proc_ref = _server_process
    was_running = is_running()

    # Health belongs to the session that is ending; never carry it over.
    _reset_health_cache()

    if not was_running and not pid:
        _server_process = None
        _server_pid = None
        _last_argv = []
        _last_llama_bin = ""
        _active_ctx = 0
        _close_log_file_handle()
        return {"ok": True}

    try:
        if platform.system() == "Windows" and pid:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=15,
                check=False,
            )
        elif proc_ref and proc_ref.poll() is None:
            proc_ref.kill()

        _close_log_file_handle()
        _server_process = None
        _server_pid = None
        _last_argv = []
        _last_llama_bin = ""
        _active_ctx = 0
        return {"ok": True}
    except Exception as e:
        _server_process = None
        _server_pid = None
        _close_log_file_handle()
        _last_argv = []
        _last_llama_bin = ""
        _active_ctx = 0
        return {"ok": False, "error": str(e)}


def get_status(use_health_cache: bool = True) -> Dict[str, Any]:
    """Return current server status.

    *use_health_cache* reuses the background checker's recent probe so the UI's
    periodic polling stays responsive even when llama-server is stalled. Callers
    that gate a state transition on healthiness (e.g. waiting for a start) should
    pass False to always get a live reading.
    """
    running = is_running()
    health = False
    if running:
        known, cached = _cached_health() if use_health_cache else (False, False)
        if known:
            health = cached
        else:
            url = f"http://127.0.0.1:{_internal_port}/v1/models"
            health = _health_request(url)
            _record_health(health)
    out: Dict[str, Any] = {
        "running": running,
        "pid": _server_pid,
        "healthy": health,
        "port": _public_port,
        "public_port": _public_port,
        "internal_port": _internal_port,
        "proxy_running": False,
    }
    if running:
        out["launch_commands"] = get_launch_commands()
    return out


def get_logs(n_lines: int = 200) -> List[str]:
    """Return the last *n_lines* from the log file."""
    if not _log_path:
        return []
    with _log_lock:
        return tail_lines(_log_path, n_lines)
