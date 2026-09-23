"""
run.py – One-liner to start the Web Control Panel.

Usage:
    python run.py              (from llm-manager directory)
    python -m server           (with uvicorn)
"""

import os
import socket
import sys
import uvicorn

# Ensure llm-manager directory is in path
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return False
        except OSError:
            return True


def main():
    host = os.environ.get("LOCAL_LLM_UI_HOST", "0.0.0.0")
    port = int(os.environ.get("LOCAL_LLM_UI_PORT", "8000"))

    if _port_in_use(host, port):
        print(f"错误: {host}:{port} 已被占用（WinError 10048）。")
        print("  常见原因：已有一个控制面板 / python run.py 在运行。")
        print("  处理：在旧终端按 Ctrl+C 结束，或在任务管理器中结束占用该端口的 python.exe。")
        print(f"  或换端口启动: $env:LOCAL_LLM_UI_PORT=8001; python run.py")
        sys.exit(1)

    print("Starting local-llm Web Control Panel...")
    print(f"   本机: http://127.0.0.1:{port}")
    if host in ("0.0.0.0", ""):
        print(f"   局域网: http://<本机IP>:{port}  （默认监听所有网卡）")
    else:
        print(f"   Open http://{host}:{port} in your browser")
    print("   Press Ctrl+C to stop")
    print()
    uvicorn.run("server:app", host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
