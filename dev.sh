#!/usr/bin/env bash
# 一键启动 Web 控制面板；若本机已有实例（占用 UI 端口）则先结束再启动。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PORT="${LOCAL_LLM_UI_PORT:-8000}"
CONDA_ENV="${LOCAL_LLM_CONDA_ENV:-local-llm-ui}"

is_windows_shell() {
  case "$(uname -s 2>/dev/null || true)" in
    MINGW* | MSYS* | CYGWIN*) return 0 ;;
    *) return 1 ;;
  esac
}

pids_on_port() {
  local port=$1
  if command -v lsof >/dev/null 2>&1; then
    lsof -ti:"$port" 2>/dev/null || true
    return
  fi
  if is_windows_shell; then
    netstat -ano 2>/dev/null \
      | grep -E ":${port}[[:space:]]" \
      | grep -i LISTENING \
      | awk '{print $NF}' \
      | sort -u \
      || true
    return
  fi
  if command -v fuser >/dev/null 2>&1; then
    fuser "${port}/tcp" 2>/dev/null || true
    return
  fi
  if command -v ss >/dev/null 2>&1; then
    ss -lptn "sport = :${port}" 2>/dev/null \
      | grep -oP 'pid=\K[0-9]+' \
      || true
  fi
}

kill_listeners_on_port() {
  local port=$1
  local pids
  pids="$(pids_on_port "$port" | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -u || true)"
  if [[ -z "${pids}" ]]; then
    echo "端口 ${port} 未被占用，直接启动。"
    return 0
  fi

  echo "检测到已有实例占用端口 ${port}，正在结束进程: ${pids//$'\n'/ }"
  while IFS= read -r pid; do
    [[ -z "$pid" || "$pid" == "0" ]] && continue
    if is_windows_shell; then
      taskkill //F //PID "$pid" >/dev/null 2>&1 || true
    else
      kill "$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null || true
    fi
  done <<< "$pids"

  # 等待端口释放
  for _ in $(seq 1 10); do
    if [[ -z "$(pids_on_port "$port" | tr -d '[:space:]')" ]]; then
      break
    fi
    sleep 0.3
  done
}

python_can_run_ui() {
  "$1" -c "import uvicorn" 2>/dev/null
}

select_python_launcher() {
  USE_CONDA_RUN=0
  SELECTED_CONDA_ENV=""
  SELECTED_PYTHON=""

  if [[ -n "${LOCAL_LLM_PYTHON:-}" ]]; then
    if python_can_run_ui "${LOCAL_LLM_PYTHON}"; then
      SELECTED_PYTHON="${LOCAL_LLM_PYTHON}"
      return 0
    fi
    echo "错误: LOCAL_LLM_PYTHON=${LOCAL_LLM_PYTHON} 无法 import uvicorn。" >&2
    return 1
  fi

  if command -v conda >/dev/null 2>&1; then
    local env
    for env in "${CONDA_ENV}" local-llm-ui local-llm; do
      if conda env list 2>/dev/null | grep -qE "^${env}[[:space:]]"; then
        if conda run -n "${env}" python -c "import uvicorn" >/dev/null 2>&1; then
          USE_CONDA_RUN=1
          SELECTED_CONDA_ENV="${env}"
          return 0
        fi
      fi
    done
  fi

  if command -v python >/dev/null 2>&1 && python_can_run_ui python; then
    SELECTED_PYTHON="python"
    return 0
  fi

  cat >&2 <<EOF
错误: 当前 shell 的 python 未安装 uvicorn（依赖在 Conda 环境 local-llm-ui 里）。

请先安装依赖（仅需一次）:
  conda activate local-llm-ui
  pip install -r requirements.txt

或指定解释器:
  LOCAL_LLM_PYTHON=/path/to/python ./dev.sh
  LOCAL_LLM_CONDA_ENV=local-llm-ui ./dev.sh
EOF
  return 1
}

kill_listeners_on_port "$PORT"

select_python_launcher || exit 1
if [[ "${USE_CONDA_RUN}" == "1" ]]; then
  exec conda run --no-capture-output -n "${SELECTED_CONDA_ENV}" python run.py
fi
exec "${SELECTED_PYTHON}" run.py