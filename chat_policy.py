"""
chat_policy.py – Persisted chat defaults and request-body merge for the API proxy.
"""

from __future__ import annotations

import json
import shlex
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_UI_DIR = Path(__file__).resolve().parent
_POLICY_PATH = _UI_DIR / "chat-policy.json"
_PROFILES_PATH = _UI_DIR / "profiles.json"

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
    "max_tokens": 131072,
    "max_reasoning_tokens": 262144,
    "custom_params_text": "",
    "custom_params_priority": "middle",
}

CUSTOM_PARAM_PRIORITIES = ("lowest", "middle", "highest")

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
        with open(_PROFILES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        profile = (data.get("profiles") or {}).get(profile_key) or {}
        chat = profile.get("chat") if isinstance(profile.get("chat"), dict) else {}
        legacy = _LEGACY_PROFILE_CHAT.get(profile_key) or {}
        merged = {**fallback, **legacy, **chat}
        levels = merged.get("reasoning_effort_levels")
        if isinstance(levels, list):
            merged["reasoning_effort_levels"] = tuple(str(x) for x in levels)
        elif not levels:
            merged["reasoning_effort_levels"] = ()
        return merged
    except (OSError, json.JSONDecodeError, TypeError):
        return fallback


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
        with open(_POLICY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return deepcopy(DEFAULT_POLICY)
        merged = deepcopy(DEFAULT_POLICY)
        merged.update(data)
        return merged
    except (OSError, json.JSONDecodeError):
        return deepcopy(DEFAULT_POLICY)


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
    merged["custom_params_priority"] = _clamp_custom_priority(merged.get("custom_params_priority"))
    merged["custom_params_text"] = str(merged.get("custom_params_text") or "")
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
    return merged


def policy_for_api(profile_key: str = "") -> Dict[str, Any]:
    key = profile_key or get_active_profile_key()
    meta = get_profile_chat_meta(key)
    pol = load_policy()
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
        "custom_params_priority_options": list(CUSTOM_PARAM_PRIORITIES),
    }


def _clamp_custom_priority(priority: Any) -> str:
    raw = str(priority or "middle").strip().lower()
    if raw in CUSTOM_PARAM_PRIORITIES:
        return raw
    return "middle"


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


def _apply_custom_params(
    out: Dict[str, Any],
    client: Dict[str, Any],
    custom: Dict[str, Any],
    priority: str,
) -> None:
    """Merge *custom* into *out* per priority tier (see module doc / UI help)."""
    if not custom:
        return
    pr = _clamp_custom_priority(priority)
    for path in _flatten_paths(custom):
        if pr == "highest":
            _set_by_path(out, path, _get_by_path(custom, path))
            continue
        if _path_exists(client, path):
            continue
        if pr in ("lowest", "middle"):
            _set_by_path(out, path, _get_by_path(custom, path))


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


def _apply_standard_ui_policy(
    out: Dict[str, Any],
    client: Dict[str, Any],
    pol: Dict[str, Any],
    profile_key: str,
) -> bool:
    """Apply panel UI defaults (thinking + sampling). Client-provided keys are not overwritten."""
    ctk_raw = out.get("chat_template_kwargs")
    ctk: Dict[str, Any] = deepcopy(ctk_raw) if isinstance(ctk_raw, dict) else {}

    enable_val, enable_set = _get_field(client, "enable_thinking")
    if enable_set:
        thinking = bool(enable_val)
    else:
        thinking = bool(pol.get("thinking_enabled", True))
        ctk["enable_thinking"] = thinking

    preserve_val, preserve_set = _get_field(client, "preserve_thinking")
    if not preserve_set:
        ctk["preserve_thinking"] = bool(pol.get("preserve_thinking", True))

    if supports_reasoning_effort(profile_key):
        effort_val, effort_set = _get_field(client, "reasoning_effort")
        if effort_set and str(effort_val).strip().lower() == "off":
            thinking = False
            ctk["enable_thinking"] = False
            ctk.pop("reasoning_effort", None)
        elif thinking:
            if not effort_set:
                ctk["reasoning_effort"] = normalize_effort(pol.get("reasoning_effort", "high"), profile_key)
        else:
            ctk.pop("reasoning_effort", None)
    else:
        ctk.pop("reasoning_effort", None)

    if not thinking:
        ctk["enable_thinking"] = False

    out["chat_template_kwargs"] = ctk

    samp = effective_sampling(pol, thinking)
    for sk, val in samp.items():
        if not _has_key(client, sk):
            out[sk] = val

    if not _has_key(client, "max_tokens") and pol.get("max_tokens"):
        out["max_tokens"] = int(pol["max_tokens"])

    if thinking and not _has_key(client, "max_reasoning_tokens") and pol.get("max_reasoning_tokens"):
        out["max_reasoning_tokens"] = int(pol["max_reasoning_tokens"])

    return thinking


def merge_chat_completion_body(
    body: Dict[str, Any],
    policy: Optional[Dict[str, Any]] = None,
    profile_key: str = "",
) -> Dict[str, Any]:
    """Merge client body with UI policy and custom ``--key=value`` params.

    Precedence (high → low): **最高** custom → API 客户端 → **中间** custom → UI 表单 → **最低** custom.
    """
    pol = policy if policy is not None else load_policy()
    key = profile_key or get_active_profile_key()
    client = deepcopy(body)
    out = deepcopy(body)

    custom = parse_custom_params_text(str(pol.get("custom_params_text") or ""))
    priority = _clamp_custom_priority(pol.get("custom_params_priority"))

    if custom and priority == "lowest":
        _apply_custom_params(out, client, custom, "lowest")

    _apply_standard_ui_policy(out, client, pol, key)

    if custom and priority == "middle":
        _apply_custom_params(out, client, custom, "middle")

    if custom and priority == "highest":
        _apply_custom_params(out, client, custom, "highest")

    return out


def summarize_proxy_injections(
    original: Dict[str, Any],
    merged: Dict[str, Any],
    profile_key: str = "",
) -> List[str]:
    """List fields filled by the proxy because the client did not provide them."""
    key = profile_key or get_active_profile_key()
    lines: List[str] = []
    merged_ctk = merged.get("chat_template_kwargs")
    if not isinstance(merged_ctk, dict):
        merged_ctk = {}
    orig_ctk = original.get("chat_template_kwargs")
    if not isinstance(orig_ctk, dict):
        orig_ctk = {}

    for ctk_key in proxy_ctk_keys_for_profile(key):
        _, client_set = _get_field(original, ctk_key)
        if client_set:
            continue
        if ctk_key == "reasoning_effort":
            if ctk_key in merged_ctk:
                lines.append(f"chat_template_kwargs.{ctk_key} = {merged_ctk[ctk_key]!r}")
            elif ctk_key in orig_ctk:
                lines.append(f"chat_template_kwargs.{ctk_key} = (removed, thinking off)")
            else:
                lines.append(f"chat_template_kwargs.{ctk_key} = (omitted, thinking off)")
        elif ctk_key in merged_ctk:
            lines.append(f"chat_template_kwargs.{ctk_key} = {merged_ctk[ctk_key]!r}")

    for samp_key in SAMPLING_BODY_KEYS + ("max_reasoning_tokens",):
        if _has_key(original, samp_key):
            continue
        if _has_key(merged, samp_key):
            lines.append(f"{samp_key} = {merged[samp_key]!r}")

    pol = load_policy()
    custom = parse_custom_params_text(str(pol.get("custom_params_text") or ""))
    pr = _clamp_custom_priority(pol.get("custom_params_priority"))
    for path in _flatten_paths(custom):
        if not _path_exists(merged, path):
            continue
        merged_val = _get_by_path(merged, path)
        if merged_val != _get_by_path(custom, path):
            continue
        client_had = _path_exists(original, path)
        if pr == "highest" or not client_had:
            tag = "highest" if pr == "highest" and client_had else pr
            lines.append(f"custom[{tag}] {path} = {merged_val!r}")

    if not lines:
        lines.append("(无：本请求策略/采样参数均由客户端提供，代理未补全)")

    return lines