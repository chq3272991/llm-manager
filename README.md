# llm-manager — 本地大模型 Web 控制面板

本地大语言模型（**主推 Qwen4-35B-A3B**，亦兼容 Qwen3.8-27B、Qwen3.6-35B）的 Web 控制面板，提供可视化的模型管理与 llama-server 启动参数配置。

## 项目结构

`llm-manager` 必须放在 **`local-llm` 仓库根目录下**（与 `models/` 同级）。程序会把 **上一级目录** 当作工作根目录，用于解析模型路径、`llama.cpp-bin` 等；**模型 Profile 配置** 在 `llm-manager/profiles.json`（本机私有，不入库）。

```
local-llm/                 # 工作根目录（_ROOT）
├── models/                # GGUF 权重（需自行下载，不入库）
│   ├── Qwen4-35B/         # Qwen4 主模型 + mmproj（识图需单独下载）
│   ├── Qwen3.8-27B/
│   └── Qwen3.6-35B/
├── llama.cpp-bin/         # 预编译 llama-server + CUDA 12 DLL（需自行准备）
├── cache/                 # 可选：Hugging Face 缓存（下载模型时用）
│   └── huggingface/
├── scripts/               # 可选：根目录一键启动脚本
└── llm-manager/           # ← 本项目（Web 控制面板）
    ├── README.md
    ├── requirements.txt
    ├── profiles-example.json   # 入库模板；复制为 profiles.json 后本地修改
    ├── profiles.json           # 本机生效配置（.gitignore，需自行创建）
    ├── index.html
    ├── *.py
    ├── docs/
    └── scripts/
        └── start-ui.bat
```

### 目录与文件前提（是否要先建好）

| 路径（相对 `local-llm/`） | 只开 Web 面板 `python run.py` | 在面板里 **启动 llama-server** | 仓库里通常有没有 | 说明 |
|---------------------------|-------------------------------|--------------------------------|------------------|------|
| `llm-manager/` | 需要 | 需要 | 有（本仓库） | 控制面板代码 |
| `llm-manager/profiles.json` | 需要 | 需要 | **无**（从示例复制） | 本机 Profile；由 `profiles-example.json` 复制生成，不入库 |
| `llm-manager/profiles-example.json` | 建议有 | 建议有 | 有 | 仓库内模板，勿直接改文件名提交为个人配置 |
| `models/<名称>/` + `*.gguf` | 不需要 | **需要** | 无（本机自备） | 路径须与 `profiles.json` 里各 profile 的 `model_dir` 一致；没有 GGUF 时面板能打开，但无法启动推理 |
| `llama.cpp-bin/`（含 `llama-server.exe` 与 CUDA 12 运行库 DLL） | 不需要 | **需要** | 无（本机自备） | 也可改用自编译路径 `llama.cpp/build/bin/Release`（见 `launch.py`） |
| `cache/huggingface/` | 不需要 | 不需要 | 无 | 仅在使用 `hf download` 等下载模型时建议设置 `HF_HOME` 指向此处；**不会**因启动面板而自动创建 |
| `scripts/` | 不需要 | 不需要 | 可有可无 | 根目录 `start-ui.bat` 只是快捷方式，不是运行 llama 的硬性依赖 |

**小结：**

- **仅浏览/配置**：克隆仓库、`pip install`，并在 `llm-manager` 下 **复制** `profiles-example.json` → `profiles.json` 后，即可打开 http://127.0.0.1:8000（默认同时允许局域网访问，见 `LOCAL_LLM_UI_HOST`）。
- **真正跑模型**：还须在本机准备好 **`llama.cpp-bin`** 和 **`models/.../*.gguf`**；这些目录 **不会** 由 `llm-manager` 自动下载或生成，需按 [docs/部署指引.md](docs/部署指引.md) 自行部署。

## 快速启动

### 1. 从 GitHub 克隆

```powershell
git clone https://github.com/YOUR_USERNAME/local-llm.git
cd local-llm
```

### 2. 安装依赖

```powershell
conda create -n local-llm-ui python=3.12 -y
conda activate local-llm-ui
cd llm-manager
pip install -r requirements.txt
```

### 3. 生成本机 Profile 配置

`profiles.json` **不入库**；每位使用者从模板复制一份并按本机修改（路径、端口、API Key 等）：

```powershell
cd llm-manager
Copy-Item profiles-example.json profiles.json
# 用编辑器打开 profiles.json，确认 model_dir、api_key 等符合本机
```

### 4. 启动控制面板

**方式 A：命令行启动**
```powershell
cd llm-manager
python run.py
```

**方式 B：双击启动**
```
双击 llm-manager\scripts\start-ui.bat
```

**方式 C：模块方式**
```powershell
cd llm-manager
python -m server
```

然后在浏览器打开 http://127.0.0.1:8000（局域网可用 `http://<本机IP>:8000`；仅本机时设 `$env:LOCAL_LLM_UI_HOST='127.0.0.1'`）

控制面板顶部为 **分段 Tab**：模型与启动、对话策略、运行与日志、监控（环境与 GPU 仍可在 Tab 内折叠展开）。

---

## 功能说明

1. **选择 Profile**：默认 **Qwen4-35B-A3B**（`profiles.json` 中 `default_profile` 可改），亦可切换 Qwen3.8 / Qwen3.6
2. **选择 GGUF**：自动扫描 models 目录（分片模型仅列出 `00001-of-N` 入口文件；排除 mmproj / mtp / ple）
3. **调整参数**：Qwen4 默认 **`-c 262144`（256K）**；可勾选 **Engram 卸载** 省显存；**CTX / KV / Batch** 在表单中自行调整。**识图**须 **Vision + `--mmproj`**，并视显存降低 CTX
4. **对话策略**：代理补全 `chat_template_kwargs` 与采样/输出上限（对齐 [Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) Thinking / Non-thinking 预设）。**Qwen3.6**：无 `reasoning_effort`；**Qwen3.8**：low/medium/xhigh；**Qwen4**：low/high/xhigh
5. **启动/停止**：拉起 llama-server（本机端口+1，如 18792）与 API 代理（对外端口）
6. **实时日志**：Tab 切换 llama-server / 代理请求参数

### 双端口与客户端配置

| 端口 | 角色 |
|------|------|
| 表单中的 API 端口（默认 18791） | OpenAI 兼容 API 代理（鉴权 + 策略注入） |
| API 端口 + 1（默认 18792） | llama-server（仅 127.0.0.1，请勿直连） |

- **Base URL**：`http://127.0.0.1:18791/v1`
- **API Key**：与表单中 `--api-key` 一致

## 扩展新模型

在本机 **`llm-manager/profiles.json`** 中添加新 profile 条目（勿改入库的 `profiles-example.json`，除非要更新团队默认模板）：

```json
{
  "default_profile": "qwen4-35B",
  "profiles": {
    "new-model": {
      "name": "New Model Display Name",
      "family": "qwen4",
      "model_dir": "models\\NewModel",
      "llama_bin": "llama.cpp-bin",
      "default_gguf_patterns": ["*GGUF*.gguf"],
      "exclude_patterns": ["mmproj", "MTP"],
      "defaults": { /* 同现有 defaults */ },
      "flags": { /* 同现有 flags */ }
    }
  }
}
```

## 下载模型

使用 Hugging Face CLI 下载模型到 `models/` 目录：

```powershell
conda activate local-llm-ui
cd llm-manager
python run.py  # 或其他 hf download 命令
```

参考 [docs/部署指引.md](docs/部署指引.md) 获取完整指南。

## 环境要求

- Windows 10/11
- NVIDIA GPU（推荐 RTX 3090 及以上，24GB VRAM）
- CUDA Toolkit 12.x
- Conda（Python 3.12）
- llama.cpp（预编译或自行编译）

## 注意事项

- `models/`、`llama.cpp-bin/` 等大文件目录 **不入库**，需在本机按部署指引准备；`cache/` 仅在下载模型时建议自建
- 生效的 Profile 为 **`llm-manager/profiles.json`**（本地文件，已在 `.gitignore`）；仓库内仅维护 **`profiles-example.json`** 作为默认模板
- 日志（`llm-manager/*.log`）与本地策略（`llm-manager/chat-policy.json`）由运行产生，已在 `.gitignore` 中忽略

## 参考链接

- [llama.cpp 官方仓库](https://github.com/ggml-org/llama.cpp)
- [Qwen4-35B-A3B GGUF（含 mmproj）](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
- [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Unsloth GGUF 模型](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
- [Qwen3.8-27B 模型](https://huggingface.co/Qwen/Qwen3.8-27B)
