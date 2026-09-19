"""
proxy.py – OpenAI-compatible API proxy on public_port (e.g. 18791).

Validates the same API key as llama-server, merges chat policy, forwards to
127.0.0.1:internal_port (e.g. 18792).
"""

from __future__ import annotations

import json
import secrets
import threading
from typing import Any, Dict, Optional

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from chat_policy import load_policy, merge_chat_completion_body
from launch import is_port_in_use
from proxy_request_log import append_request, mark_session_start

_proxy_thread: Optional[threading.Thread] = None
_uvicorn_server: Any = None
_running = False
_lock = threading.Lock()

_internal_port: int = 18792
_api_key: str = ""
_backend_base: str = ""


def is_running() -> bool:
    with _lock:
        return _running


def _check_auth(request: Request) -> Optional[Response]:
    if not _api_key:
        return None
    auth = request.headers.get("authorization", "")
    prefix = "Bearer "
    if not auth.startswith(prefix):
        return JSONResponse(
            status_code=401,
            content={"error": {"message": "Missing or invalid Authorization header", "type": "auth_error"}},
        )
    token = auth[len(prefix) :].strip()
    if not secrets.compare_digest(token, _api_key):
        return JSONResponse(
            status_code=401,
            content={"error": {"message": "Incorrect API key", "type": "auth_error"}},
        )
    return None


def _forward_headers(request: Request) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    for name in ("authorization", "content-type", "accept"):
        val = request.headers.get(name)
        if val:
            headers[name] = val
    if _api_key and "authorization" not in headers:
        headers["authorization"] = f"Bearer {_api_key}"
    return headers


def _create_app() -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/v1/models")
    async def v1_models(request: Request):
        err = _check_auth(request)
        if err:
            return err
        url = f"{_backend_base}/v1/models"
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
            resp = await client.get(url, headers=_forward_headers(request))
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
        )

    @app.post("/v1/chat/completions")
    async def v1_chat_completions(request: Request):
        err = _check_auth(request)
        if err:
            return err
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(status_code=400, content={"error": {"message": "Invalid JSON body"}})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": {"message": "JSON body must be an object"}})

        policy = load_policy()
        merged = merge_chat_completion_body(body, policy)
        append_request("/v1/chat/completions", body, merged)
        payload = json.dumps(merged).encode("utf-8")
        headers = _forward_headers(request)
        headers["content-type"] = "application/json"
        url = f"{_backend_base}/v1/chat/completions"
        stream = bool(merged.get("stream"))

        if stream:
            async def event_stream():
                async with httpx.AsyncClient(timeout=httpx.Timeout(None)) as client:
                    async with client.stream(
                        "POST",
                        url,
                        headers=headers,
                        content=payload,
                    ) as resp:
                        if resp.status_code >= 400:
                            data = await resp.aread()
                            yield data
                            return
                        async for chunk in resp.aiter_bytes():
                            yield chunk

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        async with httpx.AsyncClient(timeout=httpx.Timeout(7200.0)) as client:
            resp = await client.post(url, headers=headers, content=payload)
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
        )

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def v1_passthrough(request: Request, path: str):
        err = _check_auth(request)
        if err:
            return err
        url = f"{_backend_base}/v1/{path}"
        if request.url.query:
            url = f"{url}?{request.url.query}"
        body = await request.body()
        headers = _forward_headers(request)
        async with httpx.AsyncClient(timeout=httpx.Timeout(7200.0)) as client:
            resp = await client.request(
                request.method,
                url,
                headers=headers,
                content=body if body else None,
            )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
        )

    return app


def start(public_port: int, bind: str, api_key: str, internal_port: int) -> Dict[str, Any]:
    """Start the proxy HTTP server on *bind*:*public_port*."""
    global _proxy_thread, _uvicorn_server, _running
    global _internal_port, _api_key, _backend_base

    with _lock:
        if _running:
            return {"ok": False, "error": "Proxy already running"}

    import uvicorn

    _internal_port = internal_port
    _api_key = api_key or ""
    _backend_base = f"http://127.0.0.1:{internal_port}"
    mark_session_start()
    app = _create_app()
    config = uvicorn.Config(
        app,
        host=bind,
        port=public_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    def _run():
        import asyncio
        asyncio.run(server.serve())

    thread = threading.Thread(target=_run, name="llm-api-proxy", daemon=True)
    thread.start()

    for _ in range(50):
        if is_port_in_use(public_port):
            break
        import time
        time.sleep(0.1)
    else:
        with _lock:
            _running = False
            _uvicorn_server = None
            _proxy_thread = None
        return {"ok": False, "error": f"Proxy failed to bind {bind}:{public_port}"}

    with _lock:
        _uvicorn_server = server
        _proxy_thread = thread
        _running = True

    return {"ok": True, "public_port": public_port, "bind": bind}


def stop() -> Dict[str, Any]:
    """Stop the proxy HTTP server."""
    global _proxy_thread, _uvicorn_server, _running

    with _lock:
        if not _running:
            return {"ok": True}
        server = _uvicorn_server
        thread = _proxy_thread

    if server is not None:
        server.should_exit = True

    if thread is not None and thread.is_alive():
        thread.join(timeout=15)

    with _lock:
        _running = False
        _uvicorn_server = None
        _proxy_thread = None

    return {"ok": True}
