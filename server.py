"""
server.py – FastAPI application with REST API for llama-server control.

Endpoints:
  GET  /api/profiles       – list all profile names
  GET  /api/profiles/{name} – get profile definition + loaded GGUFs
  GET  /api/status         – running / health status
  GET  /api/chat-policy    – read thinking defaults for API proxy
  POST /api/chat-policy    – save thinking defaults
  POST /api/start          – start llama-server with config
  POST /api/preview-command – preview llama-server command without starting
  POST /api/stop           – stop llama-server
  GET  /api/logs           – tail logs
  GET  /api/proxy-logs     – tail proxy merged-request log
  GET  /api/config         – current active config
  GET  /api/system-info    – host / GPU / CUDA / llama runtime checks
  GET  /api/gpu-stats      – real-time GPU util & VRAM (nvidia-smi)
"""

from __future__ import annotations

import json
import os
import sys
import asyncio
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── app root ─────────────────────────────────────────────────────────
# server.py is inside llm-manager/
# _ROOT = parent of llm-manager (where models/, profiles/ are located)
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_PROFILES_PATH = _HERE / "profiles.json"
_PROFILES_EXAMPLE_PATH = _HERE / "profiles-example.json"
_UI_DIR = _HERE  # llm-manager directory

# Import launch module
sys.path.insert(0, str(_UI_DIR))
import launch as lm  # noqa: E402
import proxy as api_proxy  # noqa: E402
from chat_policy import (  # noqa: E402
    load_policy,
    read_json_cached,
    save_policy,
    policy_for_api,
)
import proxy_request_log  # noqa: E402
import system_info  # noqa: E402

# ── pydantic models ──────────────────────────────────────────────────
class StartRequest(BaseModel):
    profile_name: str
    gguf: Optional[str] = None
    overrides: Optional[Dict[str, Any]] = {}


class ChatPolicyRequest(BaseModel):
    thinking_enabled: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    preserve_thinking: Optional[bool] = None
    sampling_mode: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    presence_penalty: Optional[float] = None
    repetition_penalty: Optional[float] = None
    max_tokens: Optional[int] = None
    max_reasoning_tokens: Optional[int] = None
    custom_params_text: Optional[str] = None
    merge_priority: Optional[str] = None
    profile_name: Optional[str] = None
# ── load profiles ────────────────────────────────────────────────────
def _load_profiles() -> Dict[str, Any]:
    if not _PROFILES_PATH.is_file():
        raise HTTPException(
            503,
            f"未找到 {_PROFILES_PATH.name}。"
            f"请将 {_PROFILES_EXAMPLE_PATH.name} 复制为 {_PROFILES_PATH.name}，"
            f"再按本机 models 路径与端口等自行修改后重启面板。",
        )
    try:
        data = read_json_cached(_PROFILES_PATH)
    except json.JSONDecodeError as e:
        raise HTTPException(503, f"{_PROFILES_PATH.name} 不是合法 JSON: {e}") from e
    except OSError as e:
        raise HTTPException(503, f"无法读取 {_PROFILES_PATH.name}: {e}") from e
    # Callers index into this dict; hand back a copy so no one mutates the cache.
    return deepcopy(data)


def _load_profile(name: str) -> Dict[str, Any]:
    data = _load_profiles()
    profile = data.get("profiles", {}).get(name)
    if not profile:
        raise HTTPException(404, f"Profile '{name}' not found")
    return profile


# ── app init ─────────────────────────────────────────────────────────
app = FastAPI(title="local-llm Web Control Panel", version="0.1.0")

# Mount static files
app.mount("/static", StaticFiles(directory=str(_UI_DIR)), name="static")


@app.on_event("shutdown")
async def _on_shutdown():
    """Stop API proxy and llama-server on app shutdown."""
    if api_proxy.is_running():
        await asyncio.to_thread(api_proxy.stop)
    if lm.is_running():
        await asyncio.to_thread(lm.stop)


async def _wait_llama_healthy(timeout_sec: int = 120) -> tuple[bool, str]:
    for _ in range(timeout_sec):
        # Always probe live: a cached reading could report False mid-startup and
        # make a perfectly good start look failed.
        status = lm.get_status(use_health_cache=False)
        if status.get("healthy"):
            return True, ""
        if not lm.is_running():
            hint = await asyncio.to_thread(lm.summarize_llama_failure)
            return False, hint or "llama-server 进程已退出"
        await asyncio.sleep(1)
    hint = await asyncio.to_thread(lm.summarize_llama_failure)
    return False, hint or f"在 {timeout_sec} 秒内未通过健康检查（/v1/models）"


# ── serve index.html ─────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the main UI page."""
    html_path = _UI_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(404, "index.html not found")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(
            content=f.read(),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )


# ── API routes ───────────────────────────────────────────────────────
@app.get("/api/system-info")
async def api_system_info():
    """Host hardware, drivers, CUDA, and llama.cpp binary readiness."""
    preferred = "llama.cpp-bin"
    try:
        data = _load_profiles()
        key = lm.resolve_default_profile_key(data)
        prof = (data.get("profiles") or {}).get(key) if key else None
        if prof:
            preferred = str(prof.get("defaults", {}).get("llama_bin", preferred))
    except OSError:
        pass
    return await asyncio.to_thread(system_info.collect, str(_ROOT), preferred)


@app.get("/api/gpu-stats")
async def api_gpu_stats():
    """Real-time NVIDIA GPU utilization and memory usage."""
    return await asyncio.to_thread(system_info.gpu_live_stats)


@app.get("/api/profiles")
async def api_list_profiles():
    """Return all profile names and basic info."""
    data = _load_profiles()
    profiles = data.get("profiles", {})
    result = []
    for key, prof in profiles.items():
        result.append({
            "name": key,
            "display": prof.get("name", key),
            "model_dir": prof.get("model_dir", ""),
            "family": prof.get("family", ""),
        })
    return {
        "default_profile": lm.resolve_default_profile_key(data),
        "profiles": result,
    }


@app.get("/api/profiles/{profile_name}")
async def api_get_profile(profile_name: str):
    """Return full profile definition + list of available GGUFs."""
    profile = _load_profile(profile_name)
    root = str(_ROOT)

    model_dir = profile.get("model_dir", "")
    patterns = profile.get("default_gguf_patterns", [])
    exclude = profile.get("exclude_patterns", [])

    ggufs = lm.list_ggufs(model_dir, patterns, exclude, root)

    # If no ggufs found, also try a broader search
    if not ggufs:
        model_full = os.path.join(root, model_dir)
        if os.path.isdir(model_full):
            ggufs = [
                str(g)
                for g in Path(model_full).glob("*.gguf")
                if not lm._gguf_name_excluded(g.name, exclude)
                and lm.is_primary_gguf_entry(g)
            ]

    vision = profile.get("vision") or {}
    mmprojs = lm.list_mmprojs(
        model_dir,
        vision.get("mmproj_patterns", ["mmproj*.gguf"]),
        vision.get("prefer_mmproj_names", []),
        root,
    ) if vision else []

    return {
        "name": profile_name,
        "profile": profile,
        "ggufs": ggufs,
        "gguf_warnings": lm.gguf_warnings_for_paths(ggufs),
        "mmprojs": mmprojs,
    }


@app.get("/api/status")
async def api_status():
    """Return current running/health status."""
    status = lm.get_status()
    status["proxy_running"] = api_proxy.is_running()
    return status


@app.get("/api/chat-policy")
async def api_get_chat_policy(profile: Optional[str] = None):
    key = profile or lm._profile_key or ""
    return policy_for_api(key)


@app.post("/api/chat-policy")
async def api_set_chat_policy(req: ChatPolicyRequest):
    current = load_policy()
    data = req.model_dump(exclude_unset=True)
    profile_name = data.pop("profile_name", None) or lm._profile_key or ""
    current.update(data)
    return save_policy(current, profile_name)


@app.post("/api/preview-command")
async def api_preview_command(req: StartRequest):
    """Preview the llama-server command for the current form state, without starting."""
    profile = _load_profile(req.profile_name)
    root = str(_ROOT)

    gguf = req.gguf
    if not gguf:
        model_dir = profile.get("model_dir", "")
        patterns = profile.get("default_gguf_patterns", [])
        exclude = profile.get("exclude_patterns", [])
        gguf = lm.find_gguf(model_dir, patterns, exclude, root)
    if not gguf:
        raise HTTPException(400, "No GGUF found for this profile. Please select one.")

    commands = await asyncio.to_thread(
        lm.preview_launch_commands, root, profile, gguf, req.overrides
    )
    if not commands:
        raise HTTPException(400, "无法生成预览命令（llama-server 可执行文件或配置缺失）")
    return commands


@app.post("/api/start")
async def api_start(req: StartRequest):
    """Start llama-server with the given profile and overrides."""
    profile = _load_profile(req.profile_name)
    root = str(_ROOT)

    # Resolve GGUF
    gguf = req.gguf
    if not gguf:
        # Auto-select first from profile
        model_dir = profile.get("model_dir", "")
        patterns = profile.get("default_gguf_patterns", [])
        exclude = profile.get("exclude_patterns", [])
        found = lm.find_gguf(model_dir, patterns, exclude, root)
        if not found:
            raise HTTPException(400, "No GGUF found for this profile. Please select one.")
        gguf = found

    # Port conflict check (public API port + llama internal port)
    ov = req.overrides or {}
    public_port = int(ov.get("port", profile["defaults"]["port"]))
    internal_port = public_port + 1
    if lm.is_port_in_use(public_port):
        raise HTTPException(409, f"Port {public_port} (API proxy) is already in use")
    if lm.is_port_in_use(internal_port):
        raise HTTPException(409, f"Port {internal_port} (llama-server) is already in use")

    try:
        gguf_check = gguf
        lm.build_argv(root, profile, gguf_check, req.overrides)
    except FileNotFoundError as e:
        raise HTTPException(400, str(e)) from e

    gguf_issue = lm.describe_gguf_readiness(gguf)
    if gguf_issue:
        raise HTTPException(400, gguf_issue)

    llama_issue = lm.llama_too_old_for_profile(
        root, profile, req.profile_name, req.overrides
    )
    if llama_issue:
        raise HTTPException(400, llama_issue)

    result = await asyncio.to_thread(
        lm.start, root, profile, gguf, req.overrides, req.profile_name
    )
    if not result["ok"]:
        raise HTTPException(400, result.get("error", "Start failed"))

    healthy, fail_reason = await _wait_llama_healthy()
    if not healthy:
        await asyncio.to_thread(lm.stop)
        detail = "llama-server 启动失败"
        if fail_reason:
            detail += f": {fail_reason}"
        raise HTTPException(504, detail)

    bind = str(ov.get("bind", profile["defaults"]["bind"]))
    api_key = str(ov.get("api_key", profile["defaults"]["api_key"]))
    proxy_result = await asyncio.to_thread(
        api_proxy.start, public_port, bind, api_key, internal_port
    )
    if not proxy_result.get("ok"):
        await asyncio.to_thread(lm.stop)
        raise HTTPException(400, proxy_result.get("error", "Failed to start API proxy"))

    result["proxy_running"] = True
    result["launch_commands"] = lm.get_launch_commands()
    return result


@app.post("/api/stop")
async def api_stop():
    """Stop API proxy and llama-server."""
    if api_proxy.is_running():
        proxy_result = await asyncio.to_thread(api_proxy.stop)
        if not proxy_result.get("ok"):
            raise HTTPException(400, proxy_result.get("error", "Stop proxy failed"))
    result = await asyncio.to_thread(lm.stop)
    if not result["ok"]:
        raise HTTPException(400, result.get("error", "Stop failed"))
    return result


@app.get("/api/logs")
async def api_logs(n: int = 200):
    """Return the last N lines of llama-server log."""
    lines = lm.get_logs(n)
    return {"lines": lines}


@app.get("/api/proxy-logs")
async def api_proxy_logs(n: int = 500):
    """Return the last N lines of proxy merged-request log."""
    lines = proxy_request_log.read_tail(n)
    return {"lines": lines}


@app.get("/api/config")
async def api_config():
    """Return current active config (last used profile + port)."""
    ctx = lm.get_active_ctx()
    if ctx <= 0 and lm._profile:
        defaults = lm._profile.get("defaults") or {}
        try:
            ctx = int(defaults.get("ctx") or 0)
        except (TypeError, ValueError):
            ctx = 0
    return {
        "port": lm._public_port,
        "internal_port": lm._internal_port,
        "profile_name": lm._profile.get("name", ""),
        "profile_key": lm._profile_key,
        "proxy_bind": lm._proxy_bind,
        "ctx": ctx,
    }
