# System Architecture & Platform Guidelines: K13 Chat, NVIDIA edition (llama.cpp CUDA chat, search on the K13)

## Platform directive
This deployment runs **natively on a Windows 11 / 10 gaming PC with an NVIDIA GPU** as background processes supervised by
`scripts/k13win.py` and started at logon by **Windows Task Scheduler**. There are **no containers and no WSL**: never suggest Docker,
Compose, WSL or `host.docker.internal`. **llama.cpp (`llama-server.exe`, official CUDA build, GGUF) runs the chat model on the NVIDIA GPU.**
No Ollama, no PyTorch, no OpenVINO in this repo. Use Python for logic, PowerShell (5.1-compatible) or `.cmd` only for installer glue,
and portable paths (`pathlib`). Keep the Python under `ai/`, `web/` and `scripts/k13win.py` / `scripts/k13ctl.py` runnable on Linux too.

This is the chat-only port of `ecradtke/windows2` (the K13). The K13 keeps the RSS sync, PostgreSQL, Qdrant, the embedding model (BGE on
its NPU), backups and reports. This PC reaches the K13 over the LAN.

## Services (run as the logged-on user, hidden; `scripts\k13ctl` controls them)
| Service | Role | Default address |
|---|---|---|
| `ai` | `ai/server.py` (FastAPI), the one AI API: chat forwarded to a `llama-server.exe` child process (`ai/llama_chat.py`, internal `127.0.0.1:LLAMA_PORT`, default 8081); embedding endpoints (`/api/embed`, `/api/embeddings`, `/v1/embeddings`) forwarded to the K13 (`EMBED_URL`); NVIDIA telemetry (`ai/nvidia.py`, `nvidia-smi`). Ollama endpoints (`/api/chat`, `/api/generate`, `/api/count_tokens`, `/api/tags`, switch endpoints, `/healthz`) | `127.0.0.1:11434` |
| `web` | Streamlit portal `web/app.py` | `:8501` |

Remote, on the K13 (`K13_HOST` in `.env`): Qdrant `http://K13_HOST:6333` (`QDRANT_URL`) and the K13 AI server `http://K13_HOST:11434`
(`EMBED_URL`). Task Scheduler task: **K13 Chat** (at logon: `k13ctl start all`). Each service runs under a `k13ctl.py _supervise <svc>`
process that restarts it on failure and appends its output to `logs\<svc>.log`; state is in `K13_DATA_DIR\run\<svc>.json`.

## Hardware topology
- **NVIDIA GPU** (NVIDIA driver, CUDA runtime DLLs shipped in the llama.cpp zip): chat, official llama.cpp Windows CUDA build
  (`scripts\install-llama.ps1 -Cuda 12|13`, `K13_HOME\llama.cpp`), default `Qwen/Qwen3-8B-GGUF:Q4_K_M`. Model ids are `<hf-repo>:<quant>`;
  GGUFs go to `LLAMA_MODELS_DIR` (`K13_DATA_DIR\gguf`). `LLAMA_DEVICE` picks the GPU (`CUDA0` default).
- Per-model context caps: `CHAT_MODELS` in `ai/llama_chat.py` (llama-server `--ctx-size`, q8_0 KV cache), reported as `llm_max_context`.
  The portal's Prompt Token Allowance slider (default 32K) is the only prompt-size setting; no `.env` knobs for it.
- **CPU**: fallback only. A chat model not fully offloaded to the GPU is rolled back unless `SWITCH_ALLOW_CPU=on` (which turns llama.cpp's
  `--fit` on).
- Embeddings: never computed here. The K13's model indexed Qdrant, so the K13 must embed the questions too.
- Default folders: `K13_HOME` = `%LOCALAPPDATA%\K13`, `K13_DATA_DIR` = `K13_HOME\data` (both overridable in `.env`).

## Layout
`ai/` AI server (`server.py`, llama.cpp supervisor `llama_chat.py`, `nvidia.py`, `local_models.py`, `chat_probe.py`, `mem_report.py`,
`smoke_test.py`) - `web/` portal (`k13_services.py` drives the Services page through `scripts/k13win.py`) - `scripts/` installer
(`install.ps1`, `install-llama.ps1`), service layer (`k13win.py`, `k13ctl.py`), helpers (`_lib.ps1`) - `docs/` guides. Config is a single
`.env` parsed (never executed) by `scripts/k13win.py` and `scripts/_lib.ps1`; every service start re-reads it.

## Rules for agents
1. **Chat = llama.cpp CUDA on the NVIDIA GPU; embeddings and Qdrant = the K13.** Keep one API on port 11434; do not add Ollama,
   containers, WSL, a local Qdrant or a local embedding model.
2. **The search vector must come from the same model that indexed Qdrant**, which is the K13's. Do not switch embedding models from here.
3. **Never put secrets in git.** Credentials live only in `.env`. In `.env`: comments on their own line, no inline `# ...`; quote values with spaces.
4. Service commands and environments live in `build()` in `scripts/k13win.py`. The scheduled task is registered by `scripts/install.ps1` (`-TasksOnly`).
5. The portal reads `QDRANT_URL` (the K13) and `OLLAMA_HOST` (this PC's AI server); `EMBED_URL` / `QDRANT_URL` default from `K13_HOST`.
6. One persona: "Analytical Unbiased" (`SYSTEM_PROMPT` in `web/app.py`).
7. Windows specifics: no `/proc`, `os.fork`, signals or `malloc_trim` in Windows-only paths; use `psutil`, `subprocess` with `CREATE_NO_WINDOW`
   for hidden children, and `pathlib`. PowerShell scripts must run in Windows PowerShell 5.1.
