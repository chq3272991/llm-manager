"""
chat_policy.py – Persisted chat defaults and request-body merge for the API proxy.
"""

from __future__ import annotations

import json
import shlex
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_UI_DIR = Path(__file__).resolve().parent
_POLICY_PATH = _UI_DIR / "chat-policy.json"
_PROFILES_PATH = _UI_DIR / "profiles.json"

# ── mtime-keyed JSON read cache ───────────────────────────────────────
# The proxy hot path reads these files several times per chat request. Caching on
# (mtime_ns, size) keeps reads off the disk without needing invalidation signals;
# save_policy() drops its own entry so edits apply immediately.
_cache_lock = threading.Lock()
_json_cache: Dict[Path, Tuple[int, int, Any]] = {}


def read_json_cached(path: Path) -> Any:
    """Return parsed JSON from *path*, reusing the cached value when unchanged.

    Raises OSError / json.JSONDecodeError so callers keep their own error handling.
    Callers must treat the result as read-only; cached values are returned as-is.
    """
    stat = path.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)
    with _cache_lock:
        hit = _json_cache.get(path)
        if hit is not None and (hit[0], hit[1]) == stamp:
            return hit[2]

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with _cache_lock:
        _json_cache[path] = (stamp[0], stamp[1], data)
    return data


def invalidate_json_cache(path: Optional[Path] = None) -> None:
    """Drop one cached file, or every cached file when *path* is omitted."""
    with _cache_lock:
        if path is None:
            _json_cache.clear()
        else:
            _json_cache.pop(Path(path), None)

SAMPLING_PRESETS: Dict[str, Dict[str, float]] = {
    "thinking": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "non_thinking": {
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
}

SAMPLING_BODY_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
    "max_tokens",
)

DEFAULT_POLICY: Dict[str, Any] = {
    "thinking_enabled": True,
    "reasoning_effort": "high",
    "preserve_thinking": True,
    "sampling_mode": "thinking",
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "max_tokens": 65536,
    "max_reasoning_tokens": 131072,
    "custom_params_text": "",
    # 逗号分隔，从左到右优先级降低（左侧覆盖右侧）：api / ui / custom
    "merge_priority": "api,custom,ui",
}

MERGE_SOURCES = ("api", "ui", "custom")
# (value, label) — value 为「高 → 低」优先级
MERGE_PRIORITY_PRESETS: Tuple[Tuple[str, str], ...] = (
    ("api,custom,ui", "API > Custom > UI"),
    ("api,ui,custom", "API > UI > Custom"),
    ("custom,api,ui", "Custom > API > UI"),
    ("custom,ui,api", "Custom > UI > API"),
    ("ui,api,custom", "UI > API > Custom"),
    ("ui,custom,api", "UI > Custom > API"),
)

CTK_BASE_KEYS = ("enable_thinking", "preserve_thinking")

# Fallback when profiles.json has no ``chat`` block (older local configs).
_LEGACY_PROFILE_CHAT: Dict[str, Dict[str, Any]] = {
    "qwen36-35B": {
        "supports_reasoning_effort": False,
        "preserve_thinking_default": False,
    },
    "qwen38-27B": {
        "supports_reasoning_effort": True,
        "reasoning_effort_levels": ("low", "medium", "xhigh"),
        "reasoning_effort_default": "medium",
        "effort_style": "qwen38",
        "preserve_thinking_default": False,
    },
    "qwen4-35B": {
        "supports_reasoning_effort": True,
        "reasoning_effort_levels": ("low", "high", "xhigh"),
        "reasoning_effort_default": "high",
        "effort_style": "qwen4",
        "preserve_thinking_default": True,
    },
}


def get_active_profile_key() -> str:
    try:
        import launch as lm

        return getattr(lm, "_profile_key", "") or ""
    except ImportError:
        return ""


def resolve_context_window(profile_key: str = "") -> int:
    """Effective ``-c`` for policy caps: running server, else profile ``defaults.ctx``."""
    key = profile_key or get_active_profile_key()
    try:
        import launch as lm

        active = lm.get_active_ctx()
        if active and active > 0:
            return int(active)
    except ImportError:
        pass
    if key and _PROFILES_PATH.is_file():
        try:
            data = read_json_cached(_PROFILES_PATH)
            prof = (data.get("profiles") or {}).get(key) or {}
            ctx = (prof.get("defaults") or {}).get("ctx")
            if ctx is not None:
                return int(ctx)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return 262144


def get_profile_chat_meta(profile_key: str) -> Dict[str, Any]:
    """Per-profile thinking / effort options from profiles.json ``chat`` block."""
    fallback: Dict[str, Any] = {
        "supports_reasoning_effort": False,
        "reasoning_effort_levels": (),
        "reasoning_effort_default": "medium",
        "effort_style": "qwen38",
        "preserve_thinking_default": False,
    }
    if not profile_key or not _PROFILES_PATH.is_file():
        return fallback
    try:
        data = read_json_cached(_PROFILES_PATH)
    except (OSError, json.JSONDecodeError, TypeError):
        return fallback
    if not isinstance(data, dict):
        return fallback
    # Copy before mutating: the cached dict is shared with other readers.
    profile = dict((data.get("profiles") or {}).get(profile_key) or {})
    chat = profile.get("chat") if isinstance(profile.get("chat"), dict) else {}
    legacy = _LEGACY_PROFILE_CHAT.get(profile_key) or {}
    merged = {**fallback, **legacy, **chat}
    levels = merged.get("reasoning_effort_levels")
    if isinstance(levels, list):
        merged["reasoning_effort_levels"] = tuple(str(x) for x in levels)
    elif not levels:
        merged["reasoning_effort_levels"] = ()
    return merged


def supports_reasoning_effort(profile_key: str) -> bool:
    key = profile_key or get_active_profile_key()
    return bool(get_profile_chat_meta(key).get("supports_reasoning_effort"))


def effort_levels_for_profile(profile_key: str) -> Tuple[str, ...]:
    key = profile_key or get_active_profile_key()
    return tuple(get_profile_chat_meta(key).get("reasoning_effort_levels") or ())


def normalize_effort(effort: Any, profile_key: str = "") -> str:
    key = profile_key or get_active_profile_key()
    meta = get_profile_chat_meta(key)
    levels = meta.get("reasoning_effort_levels") or ()
    if not levels:
        return str(meta.get("reasoning_effort_default") or "medium")
    default = str(meta.get("reasoning_effort_default") or levels[0])
    raw = str(effort).strip().lower() if effort is not None and str(effort).strip() else default
    style = str(meta.get("effort_style") or "qwen38")
    if style == "qwen38":
        if raw == "high":
            raw = "xhigh"
        if raw in levels:
            return raw
        return default if default in levels else levels[0]
    if raw == "medium":
        raw = "high"
    if raw in levels:
        return raw
    return default if default in levels else levels[0]


def proxy_ctk_keys_for_profile(profile_key: str) -> Tuple[str, ...]:
    if supports_reasoning_effort(profile_key):
        return ("enable_thinking", "preserve_thinking", "reasoning_effort")
    return CTK_BASE_KEYS


def load_policy() -> Dict[str, Any]:
    if not _POLICY_PATH.exists():
        return deepcopy(DEFAULT_POLICY)
    try:
        data = read_json_cached(_POLICY_PATH)
    except (OSError, json.JSONDecodeError):
        return deepcopy(DEFAULT_POLICY)
    if not isinstance(data, dict):
        return deepcopy(DEFAULT_POLICY)
    # Copy so callers can mutate the result without touching the cached dict.
    merged = deepcopy(DEFAULT_POLICY)
    merged.update(deepcopy(data))
    return merged


def _clamp_sampling_mode(mode: Any) -> str:
    raw = str(mode or "thinking").strip().lower()
    if raw in ("thinking", "non_thinking", "custom"):
        return raw
    return "thinking"


def effective_sampling(pol: Dict[str, Any], thinking_enabled: bool) -> Dict[str, float]:
    """Resolve sampling numbers for proxy / llama defaults."""
    mode = _clamp_sampling_mode(pol.get("sampling_mode"))
    if mode == "thinking":
        base = dict(SAMPLING_PRESETS["thinking"])
    elif mode == "non_thinking":
        base = dict(SAMPLING_PRESETS["non_thinking"])
    else:
        base = {}
    if mode != "custom":
        if not thinking_enabled:
            base = dict(SAMPLING_PRESETS["non_thinking"])
        out: Dict[str, float] = {**base}
    else:
        out = {}
        for k in SAMPLING_PRESETS["thinking"]:
            if k in pol and pol[k] is not None:
                out[k] = float(pol[k])
    for k in SAMPLING_PRESETS["thinking"]:
        if mode == "custom" and k not in out and k in pol and pol[k] is not None:
            out[k] = float(pol[k])
    return out


def sampling_for_llama_startup(pol: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Subset passed to llama-server CLI (--temp, --top-p, etc.)."""
    p = pol if pol is not None else load_policy()
    thinking = bool(p.get("thinking_enabled", True))
    samp = effective_sampling(p, thinking)
    return {
        "temp": samp.get("temperature", 1.0),
        "top_p": samp.get("top_p", 0.95),
        "top_k": int(samp.get("top_k", 20)),
        "min_p": samp.get("min_p", 0.0),
    }


def save_policy(policy: Dict[str, Any], profile_key: str = "") -> Dict[str, Any]:
    merged = deepcopy(DEFAULT_POLICY)
    merged.update(policy)
    key = profile_key or get_active_profile_key()
    merged["sampling_mode"] = _clamp_sampling_mode(merged.get("sampling_mode"))
    if supports_reasoning_effort(key):
        merged["reasoning_effort"] = normalize_effort(merged.get("reasoning_effort"), key)
    merged["thinking_enabled"] = bool(merged.get("thinking_enabled", True))
    merged["preserve_thinking"] = bool(merged.get("preserve_thinking", True))
    merged["custom_params_text"] = str(merged.get("custom_params_text") or "")
    order = resolve_merge_priority(merged)
    merged["merge_priority"] = ",".join(order)
    for field in ("temperature", "top_p", "min_p", "presence_penalty", "repetition_penalty"):
        if field in merged and merged[field] is not None:
            merged[field] = float(merged[field])
    if "top_k" in merged and merged["top_k"] is not None:
        merged["top_k"] = int(float(merged["top_k"]))
    for field in ("max_tokens", "max_reasoning_tokens"):
        if field in merged and merged[field] is not None:
            merged[field] = int(merged[field])
    with open(_POLICY_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
        f.write("\n")
    # Drop our own entry: NTFS mtime granularity can be coarse enough that a
    # rewrite within the same tick would otherwise keep serving the stale copy.
    invalidate_json_cache(_POLICY_PATH)
    return merged


def policy_for_api(profile_key: str = "") -> Dict[str, Any]:
    key = profile_key or get_active_profile_key()
    meta = get_profile_chat_meta(key)
    pol = load_policy()
    order = resolve_merge_priority(pol)
    pol = {**pol, "merge_priority": ",".join(order)}
    ctx_win = resolve_context_window(key)
    pol = {**pol, "context_window": ctx_win}
    supports = supports_reasoning_effort(key)
    if supports:
        pol["reasoning_effort"] = normalize_effort(pol.get("reasoning_effort"), key)
    return {
        **pol,
        "profile_key": key,
        "supports_reasoning_effort": supports,
        "reasoning_effort_options": list(effort_levels_for_profile(key)),
        "effort_style": meta.get("effort_style", "qwen38"),
        "sampling_presets": SAMPLING_PRESETS,
        "merge_priority_presets": [
            {"value": v, "label": label} for v, label in MERGE_PRIORITY_PRESETS
        ],
        "merge_priority_label": describe_merge_priority(order),
    }


def _parse_priority_tuple(raw: str) -> Optional[Tuple[str, str, str]]:
    parts = [p.strip().lower() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 3:
        return None
    if set(parts) != set(MERGE_SOURCES):
        return None
    return parts[0], parts[1], parts[2]


def resolve_merge_priority(pol: Dict[str, Any]) -> Tuple[str, str, str]:
    """Return (api|ui|custom)×3, highest priority first. Migrates legacy policy keys."""
    explicit = pol.get("merge_priority")
    if explicit:
        parsed = _parse_priority_tuple(str(explicit))
        if parsed:
            return parsed

    vs_ui = pol.get("custom_priority_vs_ui")
    vs_api = pol.get("custom_priority_vs_api")
    if vs_ui is not None and vs_api is not None:
        ui = str(vs_ui).strip().lower()
        api = str(vs_api).strip().lower()
        if ui == "above_ui" and api == "below_api":
            return _parse_priority_tuple("api,custom,ui") or ("api", "custom", "ui")
        if ui == "above_ui" and api == "above_api":
            return _parse_priority_tuple("custom,api,ui") or ("custom", "api", "ui")
        if ui == "below_ui" and api == "below_api":
            return _parse_priority_tuple("api,ui,custom") or ("api", "ui", "custom")
        if ui == "below_ui" and api == "above_api":
            return _parse_priority_tuple("custom,ui,api") or ("custom", "ui", "api")

    legacy = str(pol.get("custom_params_priority") or "middle").strip().lower()
    if legacy == "highest":
        return ("custom", "api", "ui")
    if legacy == "lowest":
        return ("api", "ui", "custom")
    return ("api", "custom", "ui")


def describe_merge_priority(order: Tuple[str, ...]) -> str:
    labels = {"api": "API", "ui": "UI", "custom": "Custom"}
    return " > ".join(labels.get(x, x) for x in order)


def _parse_scalar(value: str) -> Any:
    s = value.strip()
    if not s:
        return ""
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        if any(c in s for c in ".eE"):
            return float(s)
        return int(s)
    except ValueError:
        pass
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    return s


def parse_custom_params_text(text: str) -> Dict[str, Any]:
    """Parse ``--key=value`` / ``--key value`` lines into a nested dict (dot paths)."""
    if not text or not str(text).strip():
        return {}
    tokens: List[str] = []
    for line in str(text).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tokens.extend(shlex.split(line, posix=False))
        except ValueError:
            tokens.extend(line.split())

    flat: Dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("--"):
            i += 1
            continue
        key_part = tok[2:].lstrip("-")
        if "=" in key_part:
            k, v = key_part.split("=", 1)
            flat[k.strip()] = _parse_scalar(v)
            i += 1
            continue
        k = key_part.strip()
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            flat[k] = _parse_scalar(tokens[i + 1])
            i += 2
        else:
            flat[k] = True
            i += 1

    nested: Dict[str, Any] = {}
    for path, val in flat.items():
        _deep_set(nested, path.replace("-", "_"), val)
    return nested


def _deep_set(root: Dict[str, Any], path: str, value: Any) -> None:
    parts = [p for p in path.split(".") if p]
    if not parts:
        return
    cur: Any = root
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def _path_exists(obj: Any, path: str) -> bool:
    parts = [p for p in path.split(".") if p]
    cur = obj
    for part in parts:
        if not isinstance(cur, dict) or part not in cur or cur[part] is None:
            return False
        cur = cur[part]
    return True


def _flatten_paths(obj: Any, prefix: str = "") -> List[str]:
    paths: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                paths.extend(_flatten_paths(v, p))
            else:
                paths.append(p)
    return paths


def _deep_merge(target: Dict[str, Any], patch: Dict[str, Any]) -> None:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            _deep_merge(target[k], v)
        else:
            target[k] = deepcopy(v)


def _get_by_path(obj: Dict[str, Any], path: str) -> Any:
    cur: Any = obj
    for part in path.split("."):
        cur = cur[part]
    return cur


def _set_by_path(obj: Dict[str, Any], path: str, value: Any) -> None:
    _deep_set(obj, path, value)


def _has_key(body: Dict[str, Any], key: str) -> bool:
    return key in body and body[key] is not None


def _get_field(body: Dict[str, Any], key: str) -> Tuple[Any, bool]:
    """Return (value, client_provided) from chat_template_kwargs or top-level body."""
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict) and key in ctk and ctk[key] is not None:
        return ctk[key], True
    if _has_key(body, key):
        return body[key], True
    return None, False


def build_ui_layer(pol: Dict[str, Any], profile_key: str) -> Dict[str, Any]:
    """Full payload the UI form would apply (independent of client request)."""
    thinking = bool(pol.get("thinking_enabled", True))
    layer: Dict[str, Any] = {}
    ctk: Dict[str, Any] = {
        "enable_thinking": thinking,
        "preserve_thinking": bool(pol.get("preserve_thinking", True)),
    }
    if supports_reasoning_effort(profile_key) and thinking:
        ctk["reasoning_effort"] = normalize_effort(pol.get("reasoning_effort", "high"), profile_key)
    if not thinking:
        ctk["enable_thinking"] = False
    layer["chat_template_kwargs"] = ctk
    layer.update(effective_sampling(pol, thinking))
    if pol.get("max_tokens"):
        layer["max_tokens"] = int(pol["max_tokens"])
    if thinking and pol.get("max_reasoning_tokens"):
        layer["max_reasoning_tokens"] = int(pol["max_reasoning_tokens"])
    return layer


def _winner_for_path(
    path: str,
    layers: Dict[str, Dict[str, Any]],
    priority_high_first: Tuple[str, ...],
) -> Optional[str]:
    for name in priority_high_first:
        if _path_exists(layers[name], path):
            return name
    return None


def merge_chat_completion_body(
    body: Dict[str, Any],
    policy: Optional[Dict[str, Any]] = None,
    profile_key: str = "",
) -> Dict[str, Any]:
    """Merge [API] client body, [UI] form policy, [Custom] params by ``merge_priority``."""
    pol = policy if policy is not None else load_policy()
    key = profile_key or get_active_profile_key()
    priority = resolve_merge_priority(pol)
    apply_low_to_high = list(reversed(priority))

    layers: Dict[str, Dict[str, Any]] = {
        "api": deepcopy(body),
        "ui": build_ui_layer(pol, key),
        "custom": parse_custom_params_text(str(pol.get("custom_params_text") or "")),
    }

    out: Dict[str, Any] = {}
    for name in apply_low_to_high:
        _deep_merge(out, layers[name])
    return out


def summarize_proxy_injections(
    original: Dict[str, Any],
    merged: Dict[str, Any],
    profile_key: str = "",
) -> List[str]:
    """Describe merge result vs original request (by merge_priority)."""
    key = profile_key or get_active_profile_key()
    pol = load_policy()
    priority = resolve_merge_priority(pol)
    layers = {
        "api": original,
        "ui": build_ui_layer(pol, key),
        "custom": parse_custom_params_text(str(pol.get("custom_params_text") or "")),
    }
    lines: List[str] = [f"合并优先级: {describe_merge_priority(priority)}"]

    paths: set[str] = set(_flatten_paths(merged)) | set(_flatten_paths(original))
    for path in sorted(paths):
        orig_val = _get_by_path(original, path) if _path_exists(original, path) else None
        if not _path_exists(merged, path):
            continue
        merged_val = _get_by_path(merged, path)
        if orig_val == merged_val:
            continue
        winner = _winner_for_path(path, layers, priority) or "?"
        lines.append(f"[{winner}] {path} = {merged_val!r}")

    if len(lines) == 1:
        lines.append("(请求合并后与客户端原 JSON 无差异)")

    return lines