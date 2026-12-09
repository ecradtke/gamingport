# K13 Chat, NVIDIA edition: install guide (Windows 11 / 10 gaming PC)

This PC runs only the **chat** side of the K13 AI Hub:
- **Chat:** llama.cpp's `llama-server.exe` (official CUDA build, GGUF models) on your **NVIDIA GPU**. `scripts\install-llama.cmd` downloads it.
- **Portal:** the same Streamlit portal as on the K13 (Intelligence RAG, Model Switcher, Services, Config).

Search still uses the **K13** over your LAN:
- **Qdrant** on the K13 holds the articles (its RSS sync keeps them up to date every 5 minutes).
- The **K13's embedding model** (BGE on its NPU) turns each question into a search vector, so the question and the stored
  articles are always embedded by the same model.

```
 gaming PC (NVIDIA)                                         K13 (LAN)
 browser ─► web (Streamlit :8501) ─┬─► ai (AI server :11434) ─┬─ llama-server (CUDA, :8081): chat on the GPU
                                   │                          └─ /api/embed ──────────────► K13 AI server :11434 (BGE on the NPU)
                                   └─────────────────────────────────────────────────────► K13 Qdrant :6333 (rss_articles)
```

No containers, no WSL. Everything runs as **you**, hidden, and starts when you **log on** (Task Scheduler task **K13 Chat**).

## 0. Prerequisites
1. **NVIDIA driver:** the latest Game Ready or Studio driver from <https://www.nvidia.com/drivers> (or the NVIDIA App). Reboot.
   `nvidia-smi` in a terminal should list your card. You do **not** need the CUDA Toolkit: llama.cpp's zip brings its own CUDA runtime.
2. **Python 3.12** (3.11 and 3.13 work too): `winget install Python.Python.3.12`
3. **Git:** `winget install Git.Git`

Open a **new** terminal after installing so `py` and `git` are on the PATH.

## 1. Open the K13 to this PC (do this on the K13)
The K13 listens only on itself for the AI server by default. In the K13's `.env`:
```
OV_HOST=0.0.0.0
QDRANT_BIND=0.0.0.0
```
Then allow the two ports through the K13's firewall for your private network (admin PowerShell on the K13):
```powershell
New-NetFirewallRule -DisplayName 'K13 AI Hub (LAN: AI server + Qdrant)' -Direction Inbound -Protocol TCP -LocalPort 11434,6333 -Profile Private -Action Allow
```
and restart its services: `scripts\k13ctl restart all`. Note the K13's IP address (`ipconfig`).

Anyone on your LAN can now use the K13's AI server and Qdrant, so keep this to a private home network.

## 2. Install on the gaming PC
```powershell
git clone https://github.com/ecradtke/gamingport C:\k13chat
cd C:\k13chat
scripts\install.cmd            # first run creates .env and stops
notepad .env                   # set K13_HOST to the K13's IP address
scripts\install.cmd            # installs everything and starts it
scripts\k13ctl k13             # checks Qdrant + embeddings on the K13
scripts\k13ctl logs ai         # first start downloads the chat model (~5 GB)
```
Open <http://localhost:8501>.

What the installer does: checks the NVIDIA driver, finds Python, creates `.venv` (portal, k13ctl) and `.venv-ai` (the AI server: FastAPI only,
no PyTorch), downloads llama.cpp's newest **CUDA 12** Windows build plus its CUDA runtime DLLs into `%LOCALAPPDATA%\K13\llama.cpp`,
registers the **K13 Chat** logon task and starts the `ai` and `web` services.

Options: `-Cuda 13` (newest drivers, RTX 20 series and later), `-WithLauncher` (Start menu + desktop shortcut), `-OpenFirewall` (open the
portal on port 8501 to your LAN), `-SkipLlama`, `-TasksOnly`, `-Python <exe>`.

## 3. Pick a chat model for your VRAM
The model and its KV cache (32K tokens, q8_0) must fit in VRAM, or the switch is rolled back. Rough needs:

| Card VRAM | Good default | Also fits |
|---|---|---|
| 6 GB | Phi-4 Mini, Qwen3 4B | Gemma 3 4B |
| 8 GB | Qwen3 8B (default) | Llama 3.1 8B |
| 12 GB | Qwen3 8B, Gemma 3 12B | Qwen3 14B at a smaller context |
| 16 GB and up | Qwen3 14B | Gemma 3 12B |

Switch on the **Model Switcher** page, or set `CHAT_MODEL` in `.env` and `scripts\k13ctl restart ai`. `scripts\k13ctl probe` sends prompts of
growing size to check that the context really fits. A game running at the same time uses VRAM too: if a switch fails while gaming,
close the game or pick a smaller model. *Reload chat model* on the Model Switcher page frees the KV cache.

## 4. Everyday commands
| What | Command |
|---|---|
| Status of everything | `scripts\k13ctl status` |
| Restart one service | `scripts\k13ctl restart ai` (`ai`, `web`, `all`) |
| Logs | `scripts\k13ctl logs ai` / `logs web` |
| GPU (VRAM, load, temperature) | `scripts\k13ctl gpu` |
| Link to the K13 | `scripts\k13ctl k13` |
| Smoke test (embedding via the K13 + chat) | `scripts\k13ctl test` |
| Memory per process | `scripts\k13ctl mem` |
| Update code and packages | `scripts\update.cmd` |
| Upgrade llama.cpp | `scripts\install-llama.cmd` (`-Cuda 13` for the CUDA 13 build) |
| Uninstall (keeps data) | `scripts\uninstall.cmd` |

## 5. Troubleshooting
- **Chat runs on the CPU / a switch is rolled back:** run `scripts\diagnose-gpu.cmd`. It shows the driver, VRAM in use, the CUDA runtime
  DLLs, the devices llama.cpp sees and the `offloaded N/M layers` log line. Usual causes: an old NVIDIA driver (update it, or
  `scripts\install-llama.cmd -Cuda 12`), or not enough free VRAM (close the game, pick a smaller model).
- **`llama-server` exits with 0xC0000135:** a DLL is missing. Rerun `scripts\install-llama.cmd` (it installs the `cudart` DLLs next to
  `llama-server.exe`) and make sure the Visual C++ runtime is installed.
- **Search says the K13 is not reachable:** `scripts\k13ctl k13` prints which part failed and the fix. Check `K13_HOST` here, and on the K13
  `OV_HOST=0.0.0.0`, `QDRANT_BIND=0.0.0.0` and the firewall rule from step 1.
- **Two NVIDIA GPUs:** set `LLAMA_DEVICE=CUDA1` in `.env` to use the second one.

## Linux
The Python code (`ai/`, `web/`, `scripts/k13win.py`, `scripts/k13ctl.py`) is portable. On a Linux box with an NVIDIA driver, get a CUDA build of `llama-server`
(the Ubuntu CUDA build on the llama.cpp releases page, or build it with `cmake -B build -DGGML_CUDA=ON`), set `LLAMA_SERVER_BIN` and `K13_HOST` in `.env`, create the
two venvs (`python3 -m venv .venv && .venv/bin/pip install -r web/requirements.txt`, and the same for `.venv-ai` with `ai/requirements.txt`),
then `python3 scripts/k13ctl.py start all`. The Windows-only parts are the PowerShell installers and the Task Scheduler task.
