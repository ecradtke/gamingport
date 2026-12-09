# Platform Rule: K13 Chat, NVIDIA edition (Windows native, no containers, no WSL)

- Hardware: a Windows 11 / 10 gaming PC with an NVIDIA GPU (VRAM decides which chat models fit). Services are background processes supervised by `scripts/k13win.py`, started at logon by Task Scheduler (**K13 Chat**).
- Chat: **llama.cpp** `llama-server.exe` (official CUDA build, GGUF) on the NVIDIA GPU, started by `ai/server.py` (port 11434).
- Search: **the K13 over the LAN**. Qdrant at `http://K13_HOST:6333`; question embeddings from the K13's AI server at `http://K13_HOST:11434` (BGE on its NPU, 768 dims), forwarded by `ai/server.py`.
- No Docker, no WSL, no Ollama, no local Qdrant or embedding model. Use `scripts\k13ctl`, `scripts\install.cmd`, `scripts\install-llama.cmd`, `scripts\update.cmd`.
