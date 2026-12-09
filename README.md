# K13 Chat - NVIDIA edition (llama.cpp CUDA chat on a gaming PC, search on the K13)

The chat side of the [K13 AI Hub](https://github.com/ecradtke/windows2), rebuilt to run its LLM on an **NVIDIA GPU**. It runs natively on
Windows 11 / 10 as plain background processes (no Docker, no WSL), and the Python is portable to Linux.

This PC only **chats**. The **K13** keeps doing everything else: the FreshRSS → PostgreSQL → Qdrant sync, the embedding model, Qdrant itself,
backups and reports. The portal here searches the K13's Qdrant and asks the K13 to embed each question, so the search vectors always
match the stored ones.

```
 gaming PC (NVIDIA)                                         K13 (LAN)
 browser ─► web (Streamlit :8501) ─┬─► ai (AI server :11434) ─┬─ llama-server (CUDA, :8081): chat on the GPU
                                   │                          └─ /api/embed ──────────────► K13 AI server :11434 (BGE on the NPU)
                                   └─────────────────────────────────────────────────────► K13 Qdrant :6333 (rss_articles)
```

| Piece | What it is | Port |
|---|---|---|
| `ai` | `ai/server.py`: Ollama-style API. Chat via llama.cpp `llama-server.exe` (official **CUDA** build, GGUF) which it starts and supervises; embedding calls (`/api/embed`, `/api/embeddings`, `/v1/embeddings`) forwarded to the K13; live VRAM / load / temperature from `nvidia-smi` | 11434 (this PC only by default) |
| `web` | Streamlit portal with tabs: **Intelligence RAG** (chat, search, filters, context token slider), **Model Switcher**, **k13ctl Services** and **Config (.env)** | 8501 |

What changed from windows2: Vulkan on the Intel Arc iGPU → **CUDA on the NVIDIA GPU**; OpenVINO on the Intel NPU → embeddings **borrowed from
the K13**; local Qdrant, RSS sync, daily brief, reports and backups removed (they stay on the K13). The AI server no longer needs PyTorch or
OpenVINO, so its Python environment is a few MB of FastAPI.

## Quick start

Prerequisites: the latest NVIDIA driver (nvidia.com/drivers), `winget install Python.Python.3.12`, `winget install Git.Git`.
On the **K13**: `OV_HOST=0.0.0.0` and `QDRANT_BIND=0.0.0.0` in its `.env`, TCP 11434 + 6333 open in its firewall (see the guide).

```powershell
git clone https://github.com/ecradtke/gamingport C:\k13chat
cd C:\k13chat
scripts\install.cmd            # first run creates .env and stops: set K13_HOST, then run again
notepad .env
scripts\install.cmd
scripts\k13ctl k13             # Qdrant + embeddings on the K13 reachable?
scripts\k13ctl logs ai         # first start downloads the chat model (~5 GB)
scripts\k13ctl status
```

Full guide (K13 side, VRAM sizing, troubleshooting, Linux): [docs/install_windows.md](docs/install_windows.md).

## Scripts (`scripts\`)

Each `.ps1` has a `.cmd` twin that runs it without changing PowerShell's execution policy.

| Script | Purpose |
|---|---|
| `install.cmd` / `install.ps1` | Idempotent installer: NVIDIA check, Python envs, llama.cpp CUDA, Task Scheduler task, start services |
| `install-llama.cmd` | Download (or upgrade) the official llama.cpp Windows CUDA build plus its CUDA runtime DLLs: CUDA 12 by default, `-Cuda 13` for the newest drivers |
| `k13ctl.cmd` / `k13ctl.py` | `status`, `start/stop/restart <svc>`, `logs <svc>`, `test`, `k13`, `gpu`, `mem`, `probe` |
| `k13win.py` | The service layer: builds each service's command and environment from `.env`, supervises it, keeps logs in `logs\` |
| `update.cmd` | `git pull`, refresh packages and the task, restart services |
| `diagnose-gpu.cmd` | Read-only report on why the model runs on the CPU instead of the NVIDIA GPU, and whether the K13 is reachable |
| `desktop-launcher.cmd` | Adds a "K13 Chat" Start menu + desktop shortcut that opens the portal |
| `uninstall.cmd` | Stop the services and remove the scheduled task (data kept) |
| `_lib.ps1` | Shared helpers for the PowerShell scripts (`.env` parsing, paths, downloads, task registration) |

## Notes
- Settings live only in `.env` (gitignored; the installer makes it readable only by you). Quote values with spaces.
- Services start when you log on (Task Scheduler **K13 Chat**) and run hidden; `scripts\k13ctl stop all` stops them, e.g. to free VRAM
  for a game.
- A chat model that does not fit entirely in VRAM is rolled back (set `SWITCH_ALLOW_CPU=on` to let llama.cpp put some layers on the CPU).
  Rough VRAM at a 32K context: 8B Q4_K_M ~7.5 GB, 12B ~10-11 GB, 14B ~12 GB.
- **Per-model context caps** live in `CHAT_MODELS` in `ai/llama_chat.py`. Check each model on your card with `scripts\k13ctl probe`.
- The embedding model is chosen on the K13 (it indexed Qdrant). The Model Switcher here shows it but does not change it.
- If the portal is reachable from your LAN, set `SERVICE_CONTROLS_PIN` in `.env`, or `SERVICE_CONTROLS=off`.
- Developer rules for AI assistants: [AGENTS.md](AGENTS.md).
