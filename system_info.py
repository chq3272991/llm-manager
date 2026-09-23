"""
system_info.py – Host hardware, NVIDIA/CUDA, and llama.cpp runtime checks for the UI.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import launch as lm


def _windows_cpu_topology() -> Tuple[Optional[int], Optional[int], int]:
    """Return (p_cores, e_cores, thread_count) using GetLogicalProcessorInformationEx."""
    if platform.system() != "Windows":
        return None, None, os.cpu_count() or 0

    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        RelationProcessorCore = 0

        class GROUP_AFFINITY(ctypes.Structure):
            _fields_ = [
                ("Mask", ctypes.c_size_t),
                ("Group", wintypes.WORD),
                ("Reserved", wintypes.WORD * 3),
            ]

        ga_size = ctypes.sizeof(GROUP_AFFINITY)
        buf_size = wintypes.DWORD(0)
        kernel32.GetLogicalProcessorInformationEx(
            wintypes.DWORD(RelationProcessorCore),
            None,
            ctypes.byref(buf_size),
        )
        if buf_size.value == 0:
            return None, None, os.cpu_count() or 0

        raw = (ctypes.c_byte * buf_size.value)()
        if not kernel32.GetLogicalProcessorInformationEx(
            wintypes.DWORD(RelationProcessorCore),
            ctypes.byref(raw),
            ctypes.byref(buf_size),
        ):
            return None, None, os.cpu_count() or 0

        def _le(start: int, length: int) -> int:
            chunk = bytes(b & 0xFF for b in raw[start : start + length])
            return int.from_bytes(chunk, "little")

        offset = 0
        by_class: Dict[int, int] = {}
        threads = 0

        while offset < buf_size.value:
            rel = _le(offset, 4)
            size = _le(offset + 4, 4)
            if size < 8:
                break

            if rel == RelationProcessorCore:
                eff = raw[offset + 9]
                group_count = _le(offset + 30, 2)
                core_threads = 0
                mask_base = offset + 32
                ptr_size = ctypes.sizeof(ctypes.c_size_t)
                for i in range(group_count):
                    pos = mask_base + i * ga_size
                    mask = _le(pos, ptr_size)
                    core_threads += bin(mask).count("1")
                threads += core_threads
                by_class[eff] = by_class.get(eff, 0) + 1

            offset += size

        if not by_class:
            return None, None, os.cpu_count() or 0

        classes = sorted(by_class.keys())
        if len(classes) >= 2:
            e_cores = by_class.get(min(classes), 0)
            p_cores = sum(by_class[c] for c in classes if c != min(classes))
            return p_cores, e_cores, threads or (os.cpu_count() or 0)

        only = classes[0]
        total = by_class[only]
        return total, 0, threads or (os.cpu_count() or 0)
    except Exception:
        return None, None, os.cpu_count() or 0


def _linux_cpu_topology() -> Tuple[Optional[int], Optional[int], int]:
    if platform.system() != "Linux":
        return None, None, os.cpu_count() or 0
    cpu_root = Path("/sys/devices/system/cpu")
    if not cpu_root.is_dir():
        return None, None, os.cpu_count() or 0
    p_cores = 0
    e_cores = 0
    threads = 0
    seen_cores: set = set()
    for cpu_dir in sorted(cpu_root.glob("cpu[0-9]*")):
        threads += 1
        core_id_path = cpu_dir / "topology" / "core_id"
        pkg_path = cpu_dir / "topology" / "physical_package_id"
        if not core_id_path.is_file() or not pkg_path.is_file():
            continue
        try:
            core_key = (pkg_path.read_text().strip(), core_id_path.read_text().strip())
        except OSError:
            continue
        if core_key in seen_cores:
            continue
        seen_cores.add(core_key)
        core_type_path = cpu_dir / "topology" / "core_type"
        if core_type_path.is_file():
            try:
                kind = int(core_type_path.read_text().strip())
            except (OSError, ValueError):
                kind = -1
            if kind == 2:
                p_cores += 1
            elif kind == 1:
                e_cores += 1
            else:
                p_cores += 1
        else:
            p_cores += 1
    if not seen_cores:
        return None, None, os.cpu_count() or 0
    if e_cores == 0 and p_cores > 0:
        return p_cores, 0, threads or (os.cpu_count() or 0)
    if p_cores or e_cores:
        return p_cores, e_cores, threads or (os.cpu_count() or 0)
    return None, None, os.cpu_count() or 0


def _cpu_topology() -> Dict[str, Any]:
    if platform.system() == "Windows":
        p, e, threads = _windows_cpu_topology()
    else:
        p, e, threads = _linux_cpu_topology()

    if threads <= 0:
        threads = os.cpu_count() or 0

    if p is None and e is None:
        display = f"线程数{threads}"
    elif e and e > 0:
        display = f"大核{p}，小核{e}，线程数{threads}"
    else:
        display = f"大核{p}，小核0，线程数{threads}"

    return {
        "p_cores": p,
        "e_cores": e if e is not None else 0,
        "threads": threads,
        "display": display,
    }


def _run(
    args: List[str],
    *,
    timeout: int = 20,
    cwd: Optional[str] = None,
) -> Tuple[bool, str]:
    try:
        r = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            encoding="utf-8",
            errors="replace",
        )
        out = (r.stdout or "") + (r.stderr or "")
        return r.returncode == 0, out.strip()
    except FileNotFoundError:
        return False, "command not found"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)


def _wmic_value(wmic_class: str, prop: str) -> str:
    ok, out = _run(["wmic", wmic_class, "get", prop, "/value"], timeout=15)
    if not ok or not out:
        return ""
    for line in out.splitlines():
        line = line.strip()
        if line.startswith(f"{prop}="):
            return line.split("=", 1)[1].strip()
    return ""


def _format_bytes(n: int) -> str:
    if n <= 0:
        return "—"
    gib = n / (1024 ** 3)
    if gib >= 10:
        return f"{gib:.0f} GB"
    return f"{gib:.1f} GB"


def _memory_bytes() -> int:
    if platform.system() == "Windows":
        ok, out = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ],
            timeout=12,
        )
        if ok and out.strip().isdigit():
            return int(out.strip())
    ram_raw = _wmic_value("computersystem", "TotalPhysicalMemory")
    if ram_raw.isdigit():
        return int(ram_raw)
    return 0


def _cpu_name() -> str:
    if platform.system() == "Windows":
        ok, out = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name",
            ],
            timeout=12,
        )
        if ok and out.strip():
            return out.strip()
    return _wmic_value("cpu", "Name") or platform.processor() or "—"


def _host_info() -> Dict[str, Any]:
    cpu_name = _cpu_name()
    ram_bytes = _memory_bytes()
    topo = _cpu_topology()
    os_ver = platform.version()
    return {
        "hostname": platform.node() or "—",
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": os_ver,
        "os_display": f"{platform.system()} {platform.release()} ({os_ver})",
        "machine": platform.machine(),
        "cpu": cpu_name,
        "cpu_logical": topo["threads"],
        "cpu_p_cores": topo["p_cores"],
        "cpu_e_cores": topo["e_cores"],
        "cpu_topology_display": topo["display"],
        "memory_bytes": ram_bytes,
        "memory_display": _format_bytes(ram_bytes),
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
    }


def _nvidia_info() -> Dict[str, Any]:
    ok, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        timeout=15,
    )
    devices: List[Dict[str, Any]] = []
    driver = ""
    if ok and out:
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            idx, name, drv, mem, cc = parts[0], parts[1], parts[2], parts[3], parts[4]
            if not driver:
                driver = drv
            try:
                mem_mib = int(float(mem))
                mem_display = f"{mem_mib // 1024} GB" if mem_mib >= 1024 else f"{mem_mib} MB"
            except ValueError:
                mem_display = mem
            devices.append(
                {
                    "index": idx,
                    "name": name,
                    "driver_version": drv,
                    "memory": mem_display,
                    "compute_capability": cc,
                }
            )

    cuda_driver = ""
    ok2, out2 = _run(["nvidia-smi"], timeout=10)
    if ok2:
        m = re.search(r"CUDA Version:\s*(\d+\.\d+)", out2)
        if m:
            cuda_driver = m.group(1)

    return {
        "smi_available": bool(devices),
        "driver_version": driver,
        "cuda_driver_version": cuda_driver,
        "devices": devices,
        "raw_smi": out if ok else out,
    }


def _parse_smi_number(raw: str) -> Optional[float]:
    s = (raw or "").strip()
    if not s or s.upper() in ("N/A", "[N/A]", "—"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def gpu_live_stats() -> Dict[str, Any]:
    """Real-time GPU utilization and VRAM from nvidia-smi (lightweight poll)."""
    ok, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=8,
    )
    if not ok or not out.strip():
        return {
            "ok": False,
            "error": (out or "nvidia-smi 不可用").strip()[:200],
            "devices": [],
        }

    devices: List[Dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        idx, name = parts[0], parts[1]
        gpu_util = _parse_smi_number(parts[2])
        mem_util = _parse_smi_number(parts[3])
        mem_used = _parse_smi_number(parts[4])
        mem_total = _parse_smi_number(parts[5])
        temp_c = _parse_smi_number(parts[6])

        mem_used_pct: Optional[float] = None
        if mem_used is not None and mem_total and mem_total > 0:
            mem_used_pct = round(100.0 * mem_used / mem_total, 1)

        devices.append(
            {
                "index": int(float(idx)) if _parse_smi_number(idx) is not None else idx,
                "name": name,
                "gpu_util_percent": gpu_util,
                "memory_util_percent": mem_util,
                "memory_used_mib": mem_used,
                "memory_total_mib": mem_total,
                "memory_used_percent": mem_used_pct,
                "temperature_c": temp_c,
                "memory_display": (
                    f"{int(mem_used)} / {int(mem_total)} MiB"
                    if mem_used is not None and mem_total is not None
                    else "—"
                ),
            }
        )

    return {
        "ok": bool(devices),
        "error": None if devices else "未解析到 GPU 数据",
        "devices": devices,
    }


def _cuda_toolkit_info() -> Dict[str, Any]:
    nvcc_ok, nvcc_out = _run(["nvcc", "--version"], timeout=10)
    toolkit = ""
    if nvcc_ok:
        m = re.search(r"release\s+([\d.]+)", nvcc_out, re.I)
        if m:
            toolkit = m.group(1)

    path_hints: List[str] = []
    for key in ("CUDA_PATH", "CUDA_HOME"):
        v = os.environ.get(key, "").strip()
        if v:
            path_hints.append(f"{key}={v}")

    return {
        "nvcc_available": nvcc_ok,
        "toolkit_version": toolkit,
        "nvcc_output": nvcc_out[:500] if nvcc_out else "",
        "path_hints": path_hints,
    }


def _llama_checks(root: str, preferred_bin: str = "llama.cpp-bin") -> Dict[str, Any]:
    bin_path = lm.resolve_bin_path(root, preferred_bin)
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, label: str, ok: bool, detail: str) -> None:
        checks.append({"id": check_id, "label": label, "ok": ok, "detail": detail})

    exe = os.path.join(bin_path, "llama-server.exe") if bin_path else ""
    exe_ok = bool(bin_path and os.path.isfile(exe))
    add(
        "llama_exe",
        "llama-server.exe",
        exe_ok,
        exe if exe_ok else f"未找到（已搜索 {preferred_bin} 等路径，根目录: {root}）",
    )

    dll_ok = lm.check_cuda_dll(bin_path) if bin_path else False
    missing_dlls = []
    if bin_path:
        for dll in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
            if not os.path.exists(os.path.join(bin_path, dll)):
                missing_dlls.append(dll)
    add(
        "cuda_dll",
        "CUDA 12 运行库 DLL（与 exe 同目录）",
        dll_ok,
        "齐全" if dll_ok else ("缺少: " + ", ".join(missing_dlls) if missing_dlls else "未设置 bin 目录"),
    )

    ggml_cuda = os.path.join(bin_path, "ggml-cuda.dll") if bin_path else ""
    ggml_ok = bool(ggml_cuda and os.path.isfile(ggml_cuda))
    add(
        "ggml_cuda",
        "ggml-cuda.dll",
        ggml_ok,
        ggml_cuda if ggml_ok else "未在同目录找到（可能与 exe 版本不匹配）",
    )

    device_ok = False
    device_out = ""
    version = ""
    if exe_ok:
        ver_ok, ver_out = _run([exe, "--version"], timeout=15, cwd=bin_path)
        if ver_out:
            version = ver_out.splitlines()[0][:200]
        device_ok, device_out = lm.check_cuda_device(bin_path)
    add(
        "cuda_device",
        "CUDA 设备（llama-server --list-devices）",
        device_ok,
        (device_out[:400] + "…") if len(device_out) > 400 else (device_out or "无法检测"),
    )

    critical_ok = exe_ok and dll_ok and device_ok
    return {
        "bin_path": bin_path,
        "preferred_bin": preferred_bin,
        "version": version,
        "checks": checks,
        "ready": critical_ok,
    }


def collect(root: str, llama_bin_preferred: str = "llama.cpp-bin") -> Dict[str, Any]:
    """Gather environment snapshot for the control panel."""
    root = os.path.abspath(root)
    host = _host_info()
    gpu = _nvidia_info()
    cuda = _cuda_toolkit_info()
    llama = _llama_checks(root, llama_bin_preferred)

    env = {
        "local_llm_root": root,
        "local_llm_root_env": os.environ.get("LOCAL_LLM_ROOT", "").strip() or None,
        "hf_home": os.environ.get("HF_HOME", "").strip() or None,
    }

    issues: List[str] = []
    if not gpu["smi_available"]:
        issues.append("nvidia-smi 不可用或未检测到 NVIDIA GPU")
    if not llama["ready"]:
        for c in llama["checks"]:
            if c["id"] in ("llama_exe", "cuda_dll", "cuda_device") and not c["ok"]:
                issues.append(c["label"])

    overall_ok = llama["ready"] and gpu["smi_available"]

    return {
        "ok": overall_ok,
        "issues": issues,
        "host": host,
        "gpu": gpu,
        "cuda": cuda,
        "llama": llama,
        "environment": env,
    }
