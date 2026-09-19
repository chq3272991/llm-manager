"""
chat_policy.py – Persisted chat defaults and request-body merge for the API proxy.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_UI_DIR = Path(__file__).resolve().parent
_POLICY_PATH = _UI_DIR / "chat-policy.json"

# Qwen3.8: reasoning_effort in chat_template_kwargs; Qwen3.6: only enable_thinking + preserve_thinking
PROFILE_SUPPORTS_REASONING_EFFORT: Dict[str, bool] = {
    "qwen38-27B": True,
    "qwen36-35B": False,
}

QWEN38_REASONING_EFFORT = ("low", "medium", "xhigh")

DEFAULT_POLICY: Dict[str, Any] = {
    "thinking_enabled": True,
    "reasoning_effort": "medium",
    "preserve_thinking": False,
}

CTK_BASE_KEYS = ("enable_thinking", "preserve_thinking")


def get_active_profile_key() -> str:
    try:
        import launch as lm

        return getattr(lm, "_profile_key", "") or ""
    except ImportError:
        return ""


def supports_reasoning_effort(profile_key: str) -> bool:
    key = profile_key or get_active_profile_key()
    if key in PROFILE_SUPPORTS_REASONING_EFFORT:
        return PROFILE_SUPPORTS_REASONING_EFFORT[key]
    return False


def effort_levels_for_profile(profile_key: str) -> Tuple[str, ...]:
    if supports_reasoning_effort(profile_key):
        return QWEN38_REASONING_EFFORT
    return ()


def normalize_effort(effort: Any, profile_key: str = "") -> str:
    key = profile_key or get_active_profile_key()
    if not supports_reasoning_effort(key):
        return DEFAULT_POLICY["reasoning_effort"]
    levels = QWEN38_REASONING_EFFORT
    raw = str(effort).strip().lower() if effort is not None and str(effort).strip() else "medium"
    if raw == "high":
        raw = "xhigh"
    if raw in levels:
        return raw
    return "medium"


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


def save_policy(policy: Dict[str, Any], profile_key: str = "") -> Dict[str, Any]:
    merged = deepcopy(DEFAULT_POLICY)
    merged.update(policy)
    key = profile_key or get_active_profile_key()
    if supports_reasoning_effort(key):
        merged["reasoning_effort"] = normalize_effort(merged.get("reasoning_effort"), key)
    merged["thinking_enabled"] = bool(merged.get("thinking_enabled", True))
    merged["preserve_thinking"] = bool(merged.get("preserve_thinking", False))
    with open(_POLICY_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return merged


def policy_for_api(profile_key: str = "") -> Dict[str, Any]:
    key = profile_key or get_active_profile_key()
    pol = load_policy()
    supports = supports_reasoning_effort(key)
    if supports:
        pol["reasoning_effort"] = normalize_effort(pol.get("reasoning_effort"), key)
    return {
        **pol,
        "profile_key": key,
        "supports_reasoning_effort": supports,
        "reasoning_effort_options": list(effort_levels_for_profile(key)),
    }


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


def merge_chat_completion_body(
    body: Dict[str, Any],
    policy: Optional[Dict[str, Any]] = None,
    profile_key: str = "",
) -> Dict[str, Any]:
    """Fill missing chat_template_kwargs from panel policy (client values win if present).

    Qwen3.6: only enable_thinking and preserve_thinking (no reasoning_effort).
    Qwen3.8: may also inject reasoning_effort when thinking is on.
    Does not inject sampling; those use llama-server startup defaults.
    """
    pol = policy if policy is not None else load_policy()
    key = profile_key or get_active_profile_key()
    out = deepcopy(body)

    ctk_raw = out.get("chat_template_kwargs")
    ctk: Dict[str, Any] = deepcopy(ctk_raw) if isinstance(ctk_raw, dict) else {}

    enable_val, enable_set = _get_field(out, "enable_thinking")
    if enable_set:
        thinking = bool(enable_val)
    else:
        thinking = bool(pol.get("thinking_enabled", True))
        ctk["enable_thinking"] = thinking

    preserve_val, preserve_set = _get_field(out, "preserve_thinking")
    if not preserve_set:
        ctk["preserve_thinking"] = bool(pol.get("preserve_thinking", False))

    if supports_reasoning_effort(key):
        effort_val, effort_set = _get_field(out, "reasoning_effort")
        if thinking:
            if not effort_set:
                ctk["reasoning_effort"] = normalize_effort(pol.get("reasoning_effort", "medium"), key)
        else:
            ctk.pop("reasoning_effort", None)
    else:
        ctk.pop("reasoning_effort", None)

    out["chat_template_kwargs"] = ctk
    return out


def summarize_proxy_injections(
    original: Dict[str, Any],
    merged: Dict[str, Any],
    profile_key: str = "",
) -> List[str]:
    """List chat_template_kwargs filled by the proxy because the client did not provide them."""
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

    if not lines:
        lines.append("(无：本请求 thinking 相关参数均由客户端提供，代理未补全)")

    return lines
