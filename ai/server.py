"""K13 AI server for the NVIDIA gaming PC (port 11434): chat with llama.cpp on the NVIDIA GPU (CUDA).

Chat runs in llama.cpp's llama-server (official CUDA build, GGUF models), started and supervised by this process
(ai/llama_chat.py). Embeddings are not computed here: the Qdrant collection lives on the K13 and was indexed by the
K13's own embedding model, so /api/embed, /api/embeddings and /v1/embeddings are forwarded to the K13 AI server
(EMBED_URL). That keeps the question's vector identical to the stored articles' vectors. The API is unchanged for the
portal: Ollama-style /api/chat, /api/generate, /api/embed, /api/embeddings, /api/count_tokens, /api/switch-model,
/healthz, plus OpenAI /v1/embeddings.
"""
import os
import asyncio
import time
import json
import queue
import threading
import logging
from typing import List, Optional, Dict, Any, Union
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ai-server")

import llama_chat  # noqa: E402  (after logging is configured)
import local_models  # noqa: E402
import nvidia  # noqa: E402
from llama_chat import LlamaServer, ThinkFilter  # noqa: E402

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
DEFAULT_LLM_REPO = (os.getenv("CHAT_MODEL") or "").strip() or llama_chat.DEFAULT_CHAT_MODEL
# The K13's AI server, which owns the embedding model that indexed Qdrant (e.g. http://192.168.4.30:11434).
EMBED_URL = (os.getenv("EMBED_URL") or "").strip().rstrip("/")
EMBED_TIMEOUT = float(os.getenv("EMBED_TIMEOUT", "60"))
# A model switch that only fits on the CPU is treated as a failure (and rolled back) unless this is on.
SWITCH_ALLOW_CPU = os.getenv("SWITCH_ALLOW_CPU", "off").strip().lower() in ("on", "1", "true", "yes")
LLM_THINKING = llama_chat.LLAMA_THINKING
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "2048"))
# The prompt size is set only by the portal's Prompt Token Allowance slider; the server sends prompts as they are.

# llama-server queues chat requests itself (one slot); llm_lock only serialises model switches and reloads.
llm_lock = threading.Lock()


def process_rss_mb() -> Optional[float]:
    """Resident memory of this process in MB."""
    return llama_chat.rss_mb(os.getpid())


def child_rss_mb(pid: Optional[int]) -> Optional[float]:
    return llama_chat.rss_mb(pid)


def memory_report() -> Dict[str, Any]:
    """Where the memory is: this server, llama-server (RAM + GPU buffers), the system, and leftover llama-servers."""
    pid = llama.proc.pid if llama.alive() else None
    return {
        "ai_server_rss_mb": process_rss_mb(),
        "llama_rss_mb": llama_chat.rss_mb(pid),
        "llama_gpu_mb": llama_chat.gpu_mb(pid),
        "nvidia": nvidia.nvidia_smi(),
        "stray_llama_servers": llama_chat.stray_llama_pids(pid),
        **llama_chat.system_memory(),
    }


def release_memory():
    """Run the garbage collector, then hand freed heap pages back to the OS (glibc's malloc_trim on Linux; the
    Windows heap gives large blocks back by itself)."""
    import gc
    gc.collect()
    if os.name != "nt":
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


llama = LlamaServer()
active_models_metadata = {}
llm_init_error = None
current_llm_repo = DEFAULT_LLM_REPO
model_switch_status: Dict[str, Any] = {"state": "idle", "model": DEFAULT_LLM_REPO, "error": None}
# What the K13 reports about its embedding model (refreshed by /healthz and on start-up)
remote_embed: Dict[str, Any] = {"url": EMBED_URL, "ok": False, "model": None, "hardware": None, "error": None,
                                "checked": 0.0}


def llm_ready() -> bool:
    return llama.alive() and model_switch_status["state"] != "loading"


def llm_max_context() -> Optional[int]:
    return llama.ctx if llama.alive() else None


# ------------------------------------------------------------------------------
# Embeddings: forwarded to the K13 AI server
# ------------------------------------------------------------------------------
def _embed_not_configured():
    raise HTTPException(status_code=503, detail=(
        "EMBED_URL is not set: put the K13 AI server's address in .env, e.g. EMBED_URL=http://192.168.4.30:11434, "
        "then scripts\\k13ctl restart ai. On the K13, set OV_HOST=0.0.0.0 and allow TCP 11434 in its firewall."))


def k13_post(path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    """POST to the K13 AI server. Errors become HTTP 502/503 with a reason the portal can show."""
    if not EMBED_URL:
        _embed_not_configured()
    try:
        r = requests.post(f"{EMBED_URL}{path}", json=body, timeout=EMBED_TIMEOUT)
    except requests.RequestException as e:
        remote_embed.update(ok=False, error=f"K13 not reachable at {EMBED_URL}: {e}")
        raise HTTPException(status_code=503, detail=remote_embed["error"] + " (is OV_HOST=0.0.0.0 on the K13 and "
                                                                          "port 11434 open in its firewall?)")
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"K13 AI server {path} answered HTTP {r.status_code}: {r.text[:300]}")
    remote_embed.update(ok=True, error=None)
    return r.json()


_embed_refresh_lock = threading.Lock()


def _probe_k13() -> None:
    """Ask the K13's /healthz which embedding model it runs and update remote_embed. Never raises."""
    try:
        h = requests.get(f"{EMBED_URL}/healthz", timeout=5).json()
        model = None
        try:
            st = requests.get(f"{EMBED_URL}/api/switch-embed-model/status", timeout=5).json()
            model = st.get("current_model")
        except Exception:
            pass
        remote_embed.update(ok=bool(h.get("embed_loaded", True)), model=model or remote_embed.get("model"),
                            hardware=h.get("embed_hardware"), error=h.get("embed_error"), checked=time.time())
    except Exception as e:
        remote_embed.update(ok=False, error=f"K13 not reachable at {EMBED_URL}: {e}", checked=time.time())


def refresh_remote_embed(max_age: float = 30.0) -> Dict[str, Any]:
    """The K13's embedding status. max_age=0 probes now (start-up); otherwise a stale value is refreshed in the
    background, so /healthz never waits on a K13 that is switched off (the portal polls it with a 3 s timeout)."""
    if not EMBED_URL:
        remote_embed.update(ok=False, error="EMBED_URL is not set in .env (set K13_HOST)")
        return remote_embed
    if max_age <= 0:
        _probe_k13()
    elif time.time() - remote_embed["checked"] >= max_age and _embed_refresh_lock.acquire(blocking=False):
        def run():
            try:
                _probe_k13()
            finally:
                _embed_refresh_lock.release()
        threading.Thread(target=run, daemon=True).start()
    return remote_embed


def embed_many(texts: List[str]) -> List[List[float]]:
    """Vectors for several texts, computed by the K13 (one round trip). Blocking: use asyncio.to_thread."""
    if not texts:
        return []
    data = k13_post("/api/embed", {"input": texts})
    if data.get("model"):
        remote_embed["model"] = data["model"]
    vecs = data.get("embeddings") or []
    if len(vecs) != len(texts):
        raise HTTPException(status_code=502, detail="K13 AI server returned the wrong number of embeddings")
    return vecs


# ------------------------------------------------------------------------------
# llama.cpp chat model
# ------------------------------------------------------------------------------
def load_chat_model(repo_id: str) -> None:
    """Download (if needed) and start llama-server with this model. Sets llm_init_error on failure."""
    global current_llm_repo, llm_init_error
    try:
        path = llama_chat.ensure_gguf(repo_id)
    except Exception as e:
        llm_init_error = f"Download error for {repo_id}: {e}"
        logger.error(f"[chat] {llm_init_error}")
        raise
    ctx = llama_chat.context_for(repo_id)
    try:
        llama.start(repo_id, path, ctx)
    except Exception as e:
        llm_init_error = str(e)
        logger.error(f"[chat] {llm_init_error}")
        raise
    current_llm_repo = repo_id
    llm_init_error = None


def _update_active_model_metadata():
    """Refresh active_models_metadata to reflect the current chat model."""
    for k in [k for k, v in active_models_metadata.items() if v.get("details", {}).get("format") == "gguf"]:
        del active_models_metadata[k]
    is_file = current_llm_repo.lower().endswith(".gguf") and os.path.isabs(current_llm_repo)
    short = os.path.basename(current_llm_repo)[:-5] if is_file else current_llm_repo.split("/")[-1]
    quant = (local_models._quant_from_name(current_llm_repo) or "?") if is_file else llama_chat._split_id(current_llm_repo)[1]
    entry = {"name": short, "model": short,
             "details": {"family": "llama.cpp", "quantization_level": quant, "format": "gguf"}}
    for alias in (short, current_llm_repo):
        active_models_metadata[alias] = entry


def _set_embed_metadata():
    model = remote_embed.get("model") or "BAAI/bge-base-en-v1.5"
    short = model.split("/")[-1]
    entry = {"name": short, "model": short,
             "details": {"family": "bert", "parameter_size": "base" if "base" in short.lower() else "small",
                         "format": "remote (K13)"}}
    for alias in [short, "nomic-embed-text", "bge-small-en-v1.5", "bge-base-en-v1.5", model]:
        active_models_metadata[alias] = entry


def _watchdog():
    """Restart llama-server if it dies outside a switch or reload (e.g. killed for using too much memory)."""
    global llm_init_error
    while True:
        time.sleep(10)
        p = llama.proc
        if p is None or p.poll() is None or model_switch_status["state"] == "loading":
            continue
        if not llm_lock.acquire(blocking=False):
            continue
        try:
            if llama.proc is p and p.poll() is not None:
                why = f"llama-server stopped unexpectedly (exit code {llama_chat.explain_exit(p.returncode)}): {llama.last_error()}"
                logger.error(f"[watchdog] {why}. Restarting {current_llm_repo}...")
                model_switch_status.update(state="loading", model=current_llm_repo, error=None)
                try:
                    load_chat_model(current_llm_repo)
                    model_switch_status["state"] = "ready"
                except Exception as e:
                    llama.proc = None   # give up until the next switch / reload
                    model_switch_status.update(state="error", error=f"{why}. Restart failed: {e}")
        finally:
            llm_lock.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    gpus = nvidia.nvidia_smi(max_age=0) or []
    logger.info("Starting the K13 AI server: llama.cpp chat on the NVIDIA GPU (%s), embeddings from the K13 (%s)",
                ", ".join(f"{g['name']} {int(g['vram_total_mb'] or 0)} MB" for g in gpus) or "nvidia-smi found no GPU",
                EMBED_URL or "EMBED_URL not set")
    await asyncio.to_thread(refresh_remote_embed, 0)
    if remote_embed["ok"]:
        logger.info(f"[embed] K13 embeddings OK: {remote_embed['model']} on the K13's {remote_embed['hardware']}")
    else:
        logger.warning(f"[embed] K13 embeddings not available yet: {remote_embed['error']}. Chat works; search "
                       "in the portal needs them.")
    _set_embed_metadata()

    # 2. Chat model in the background: the first start downloads the GGUF, and the API should answer meanwhile
    def _start_chat():
        model_switch_status.update(state="loading", model=DEFAULT_LLM_REPO, error=None)
        with llm_lock:
            try:
                load_chat_model(DEFAULT_LLM_REPO)
                model_switch_status["state"] = "ready"
            except Exception as e:
                model_switch_status.update(state="error", error=str(e))
            _update_active_model_metadata()
    threading.Thread(target=_start_chat, daemon=True).start()
    threading.Thread(target=_watchdog, daemon=True).start()
    yield
    logger.info("Shutting down: stopping llama-server...")
    llama.stop()


app = FastAPI(title="K13 AI server (NVIDIA CUDA llama.cpp chat)", version="3.0.0", lifespan=lifespan)


# ------------------------------------------------------------------------------
# Schemas
# ------------------------------------------------------------------------------
class OllamaChatMessage(BaseModel):
    role: str
    content: str

class OllamaChatRequest(BaseModel):
    model: str = ""
    messages: List[OllamaChatMessage]
    stream: Optional[bool] = False
    options: Optional[Dict[str, Any]] = None

class OllamaGenerateRequest(BaseModel):
    model: str = ""
    prompt: str
    system: Optional[str] = None
    stream: Optional[bool] = False
    options: Optional[Dict[str, Any]] = None

class OllamaEmbedRequest(BaseModel):
    model: Optional[str] = "nomic-embed-text"
    prompt: Optional[str] = None
    input: Optional[Union[str, List[str]]] = None

class OpenAIEmbeddingRequest(BaseModel):
    model: str = "nomic-embed-text"
    input: Union[str, List[str]]

class SwitchModelRequest(BaseModel):
    model: str = Field(..., description="GGUF model: '<hf-repo>:<quant>', e.g. 'Qwen/Qwen3-8B-GGUF:Q4_K_M'.")

class SwitchEmbedModelRequest(BaseModel):
    model: str = Field(..., description="Hugging Face repo ID of the embedding model to switch to, e.g. 'BAAI/bge-base-en-v1.5'")

class CountTokensRequest(BaseModel):
    messages: List[OllamaChatMessage]


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def ensure_llm():
    if model_switch_status["state"] == "loading":
        raise HTTPException(status_code=503, detail=f"Loading chat model {model_switch_status['model']}...")
    if not llama.alive():
        raise HTTPException(status_code=503, detail=f"Chat model is not running: {llm_init_error or 'llama-server stopped'}")


def format_chat_prompt(messages: List[Dict[str, str]]) -> str:
    """The prompt exactly as llama-server will see it, from the model's own chat template."""
    return llama.format_prompt(messages)


def answer_token_limit(n_prompt: int) -> int:
    """max_new_tokens for this prompt: MAX_NEW_TOKENS, but never past the context llama-server was started with."""
    ctx = llm_max_context()
    if ctx:
        if n_prompt >= ctx - 16:
            raise HTTPException(status_code=400, detail=(
                f"The prompt is {n_prompt:,} tokens, but {current_llm_repo} runs with a {ctx:,}-token context "
                "(prompt + answer) on this machine. Lower the Prompt Token Allowance or pick another model."))
        return max(1, min(MAX_NEW_TOKENS, ctx - n_prompt - 8))
    return MAX_NEW_TOKENS


def prepare(messages: List[Dict[str, str]]):
    """(prompt, n_prompt_tokens, n_new). Blocking: call through asyncio.to_thread."""
    ensure_llm()
    try:
        prompt = format_chat_prompt(messages)
        n_prompt = llama.count_tokens(prompt)
    except requests.RequestException as e:
        raise HTTPException(status_code=503, detail=f"llama-server did not answer: {e}")
    return prompt, n_prompt, answer_token_limit(n_prompt)


def build_gen_stats(final: dict, n_prompt: int, n_new: int, out_text: str, t0: float, t_first, t_end: float):
    """Ollama-style token/timing stats from llama-server's final chunk. Durations are in nanoseconds."""
    timings = final.get("timings") or {}
    total_s = max(t_end - t0, 1e-9)
    n_out = final.get("tokens_predicted", timings.get("predicted_n"))
    exact = n_out is not None
    if n_out is None:
        n_out = int(len(out_text) / 3.5)
    ttft_s = (timings["prompt_ms"] / 1000.0) if timings.get("prompt_ms") else ((t_first - t0) if t_first else total_s)
    eval_s = (timings["predicted_ms"] / 1000.0) if timings.get("predicted_ms") else max(total_s - ttft_s, 1e-9)
    limited = final.get("stop_type") == "limit" or n_out >= n_new
    return {
        "prompt_eval_count": n_prompt,
        "prompt_eval_new": timings.get("prompt_n"),   # tokens not served from llama-server's prompt cache
        "eval_count": n_out,
        "prompt_eval_duration": int(ttft_s * 1e9),
        "eval_duration": int(eval_s * 1e9),
        "total_duration": int(total_s * 1e9),
        "done_reason": "length" if limited else "stop",
        "metrics_exact": exact,
        "device": llama.device,
    }


def run_generation(prompt: str, n_prompt: int, n_new: int, on_text, cancelled: threading.Event) -> dict:
    """Stream one answer from llama-server, calling on_text(piece) for visible text. Returns the stats dict."""
    t0, first = time.time(), [None]
    parts, final = [], {}
    think = ThinkFilter(enabled=not LLM_THINKING)

    def emit(text):
        if text:
            if first[0] is None:
                first[0] = time.time()
            parts.append(text)
            on_text(text)

    for chunk in llama.completion_stream(prompt, n_new, cancelled.is_set):
        emit(think.feed(chunk.get("content") or ""))
        if chunk.get("stop"):
            final = chunk
    emit(think.flush())
    t_end = time.time()
    out = "".join(parts)
    release_memory()   # hand the request's buffers back to the OS (glibc keeps them otherwise)
    logger.info(f"[answer] {current_llm_repo}: prompt {n_prompt:,} tokens, answer limit {n_new:,}, "
                f"{len(out):,} chars in {t_end - t0:.1f}s: {out[:120]!r}")
    return {**build_gen_stats(final, n_prompt, n_new, out, t0, first[0], t_end),
            "prompt_trimmed": False, "prompt_tokens_capped": n_prompt}


def stream_answer(model: str, prompt: str, n_prompt: int, n_new: int, key: str):
    """NDJSON stream in Ollama's format; key is 'message' (/api/chat) or 'response' (/api/generate)."""
    def piece(text, done, extra=None):
        body = {"model": model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        body[key] = {"role": "assistant", "content": text} if key == "message" else text
        return json.dumps({**body, "done": done, **(extra or {})}) + "\n"

    async def gen():
        q: "queue.Queue" = queue.Queue()
        cancelled = threading.Event()

        def work():
            try:
                q.put({"__stats__": run_generation(prompt, n_prompt, n_new, q.put, cancelled)})
            except Exception as ex:
                logger.error(f"Inference error during stream: {ex}")
                q.put({"__stats__": {"error": f"Inference error: {ex}", "prompt_trimmed": False}})
            finally:
                q.put(None)

        threading.Thread(target=work, daemon=True).start()
        stats = {}
        try:
            while True:
                item = await asyncio.to_thread(q.get)
                if item is None:
                    yield piece("", True, stats)
                    break
                if isinstance(item, dict):
                    stats = item["__stats__"]
                    continue
                yield piece(item, False)
        finally:
            cancelled.set()   # client went away: closing the connection stops llama-server

    return StreamingResponse(gen(), media_type="application/x-ndjson")


def loaded_chat_model() -> str:
    """The chat model llama-server is actually running, whatever name the client sent in its request. Responses
    report this in "model" so logs and reports record the real model, not a config default."""
    return (llama.model_id if llama.alive() and llama.model_id else None) or current_llm_repo


def answer_once(prompt: str, n_prompt: int, n_new: int):
    parts = []
    stats = run_generation(prompt, n_prompt, n_new, parts.append, threading.Event())
    return "".join(parts), stats


# ------------------------------------------------------------------------------
# Ollama-compatible endpoints (/api/*)
# ------------------------------------------------------------------------------
@app.get("/api/tags")
@app.get("/api/models")
async def get_tags():
    return {"models": list({id(v): v for v in active_models_metadata.values()}.values())}


def _local_models_report() -> Dict[str, Any]:
    known_chat = [current_llm_repo, DEFAULT_LLM_REPO, model_switch_status.get("model") or "", *llama_chat.CHAT_MODELS]
    rep = local_models.scan_all(llama_chat.LLAMA_MODELS_DIR, known_chat, llama_chat.local_dir_for,
                                llama_chat._pick_files)
    cur_llm_path = None
    if llama.alive() and getattr(llama, "model_path", None):
        cur_llm_path = os.path.normcase(os.path.abspath(llama.model_path))
    for m in rep["models"]:
        if m["kind"] == "chat":
            m["active"] = bool(m["switch_id"]) and (
                m["switch_id"] == current_llm_repo or os.path.normcase(os.path.abspath(m["path"])) == cur_llm_path)
            m["context"] = llama_chat.context_for(m["switch_id"]) if m["switch_id"] else None
        else:
            m["active"] = False
    rep.update(current_chat_model=current_llm_repo, current_embed_model=remote_embed.get("model"))
    return rep


@app.get("/api/local-models")
async def local_models_list():
    """Every model downloaded on this computer (GGUF folders, HF cache, llama.cpp cache),
    with size, type, quantization, the id to switch to it and which ones are active."""
    return await asyncio.to_thread(_local_models_report)


@app.get("/api/version")
async def get_version():
    return {"version": "3.0.0-cuda+llama.cpp"}


_device_info_cache = None
_device_info_lock = threading.Lock()


def get_device_info():
    """(available_devices, {device: full name}) from nvidia-smi, e.g. (["CUDA0"], {"CUDA0": "NVIDIA GeForce ..."})."""
    gpus = nvidia.nvidia_smi() or []
    devices = [f"CUDA{g['index']}" for g in gpus]
    details = {f"CUDA{g['index']}": f"{g['name']} ({int(g['vram_total_mb'] or 0)} MB, driver {g['driver']})" for g in gpus}
    return devices, details


@app.get("/")
@app.get("/healthz")
async def health():
    chat_ok = llama.alive()
    emb = await asyncio.to_thread(refresh_remote_embed)
    is_healthy = chat_ok and emb["ok"]
    status_str = "healthy" if is_healthy else ("degraded" if (chat_ok or emb["ok"]) else "unhealthy")
    detected_devices, device_details = await asyncio.to_thread(get_device_info)
    details = dict(device_details)
    if llama.device_name:
        details["llama.cpp"] = f"{llama.device_name} ({llama.backend or '?'})"
    return {
        "status": status_str,
        "llm_hardware": llama.device if chat_ok else "Unknown",
        "embed_hardware": f"K13 {emb.get('hardware') or ''}".strip() if emb["ok"] else "not reachable",
        "llm_loaded": chat_ok,
        "embed_loaded": emb["ok"],
        "embed_url": EMBED_URL,
        "embed_model": emb.get("model"),
        "available_devices": detected_devices,
        "device_details": details,
        "llm_error": llm_init_error,
        "embed_error": emb.get("error"),
        "llm_fallback_reason": (f"only {llama.offload} layers on the GPU" if chat_ok and llama.device != "GPU" else None),
        "embed_fallback_reason": None,
        "gpus": nvidia.nvidia_smi(),
        "llm_engine": "llama.cpp",
        "llm_pipeline": f"llama.cpp {llama.backend or ''}".strip(),
        "llm_backend": llama.backend,
        "llm_device_name": llama.device_name,
        "llm_gpu_layers": llama.offload,
        "llm_gpu_buffers_mib": llama.gpu_buffers,
        "llm_device_log": list(llama.device_log),
        "process_rss_mb": process_rss_mb(),
        "llama_rss_mb": child_rss_mb(llama.proc.pid) if chat_ok else None,
        "memory": memory_report(),
        "llm_max_context": llm_max_context(),
        "max_new_tokens": MAX_NEW_TOKENS,
        "current_model": current_llm_repo,
        "model_switch": model_switch_status,
        "models": list(active_models_metadata.keys()),
    }


@app.get("/api/diag")
def diag():
    """Runs a short generation and reports llama-server's measured speed."""
    prompt, n_prompt, _ = prepare([{"role": "user", "content": "Count from 1 to 40."}])
    text, stats = answer_once(prompt, n_prompt, 200)
    eval_s = stats["eval_duration"] / 1e9
    return {
        "llm_hardware": llama.device,
        "model": current_llm_repo,
        "elapsed_sec": round(stats["total_duration"] / 1e9, 2),
        "tokens_per_sec": round(stats["eval_count"] / eval_s, 2) if eval_s > 0 else None,
        "output_preview": text[:100],
    }


def _reload_current_models():
    """Restart llama-server with the current model (frees its KV cache)."""
    with llm_lock:
        model_switch_status.update(state="loading", model=current_llm_repo, error=None)
        try:
            load_chat_model(current_llm_repo)
            model_switch_status["state"] = "ready"
        except Exception as e:
            model_switch_status.update(state="error", error=str(e))
    _update_active_model_metadata()
    release_memory()


@app.post("/api/reload")
@app.get("/api/reload")
async def reload_models():
    await asyncio.to_thread(_reload_current_models)
    return await health()


@app.post("/api/free-memory")
async def free_memory(reload_models: bool = False):
    """Give unused memory back to the OS. reload_models=true also restarts llama-server (frees VRAM)."""
    before = memory_report()
    if reload_models:
        await asyncio.to_thread(_reload_current_models)
    else:
        await asyncio.to_thread(release_memory)
    after = memory_report()
    logger.info(f"[free-memory] reload_models={reload_models}: before {before} | after {after}")
    return {"rss_mb_before": before["ai_server_rss_mb"], "rss_mb_after": after["ai_server_rss_mb"],
            "before": before, "after": after, "reloaded": reload_models}


@app.post("/api/switch-model")
async def switch_model(req: SwitchModelRequest):
    """Switch the chat model (restarts llama-server). The previous model is restored if the new one fails."""
    requested = req.model.strip()
    if not requested:
        raise HTTPException(status_code=400, detail="'model' field is required.")
    if model_switch_status["state"] == "loading":
        return JSONResponse(status_code=409, content={"status": "busy", "message": "A model switch is already in progress.",
                                                      "model": model_switch_status["model"]})
    model_switch_status.update(state="loading", model=requested, error=None)

    def _do_switch():
        previous = current_llm_repo if llama.alive() else None
        # 1. Download first: a wrong name or a network error leaves the current model running.
        try:
            llama_chat.ensure_gguf(requested)
        except Exception as e:
            model_switch_status.update(state="error", error=f"Download error for {requested}: {e}. The current model is still loaded.")
            logger.error(f"[switch-model] {model_switch_status['error']}")
            return
        with llm_lock:
            failure = None
            try:
                load_chat_model(requested)
                if llama.device != "GPU" and not SWITCH_ALLOW_CPU:
                    failure = (f"{requested} did not fit in the NVIDIA GPU's VRAM (layers on GPU: {llama.offload or '0'}), "
                               "which makes it far too slow. Pick a smaller model, or set SWITCH_ALLOW_CPU=on.")
            except Exception as e:
                failure = str(e)
            if failure is None:
                model_switch_status["state"] = "ready"
                logger.info(f"[switch-model] ✓ {requested} on {llama.device}, context {llama.ctx:,}")
            else:
                logger.error(f"[switch-model] ✗ {requested}: {failure}")
                restored = False
                if previous and previous != requested:
                    logger.warning(f"[switch-model] Restoring previous model {previous}...")
                    try:
                        load_chat_model(previous)
                        restored = True
                    except Exception as e:
                        logger.error(f"[switch-model] Restore failed: {e}")
                model_switch_status.update(state="error", model=requested,
                                           error=failure + (f" Restored previous model {previous}." if restored else ""))
            _update_active_model_metadata()

    threading.Thread(target=_do_switch, daemon=True).start()
    return {"status": "loading", "model": requested,
            "message": "Model switch started. Poll GET /api/switch-model/status for progress."}


@app.get("/api/switch-model/status")
async def switch_model_status():
    return {
        "switch_status": model_switch_status,
        "current_model": current_llm_repo,
        "llm_loaded": llama.alive(),
        "llm_hardware": llama.device,
        "llm_max_context": llm_max_context(),
    }


@app.post("/api/switch-embed-model")
async def switch_embed_model(req: SwitchEmbedModelRequest):
    """The embedding model belongs to the K13 (it indexed Qdrant), so it is switched there, not here."""
    raise HTTPException(status_code=400, detail=(
        "Embeddings come from the K13, which also indexes Qdrant. Switch the embedding model in the K13 portal "
        f"({EMBED_URL or 'EMBED_URL not set'}) so the stored vectors and the search vectors keep matching."))


@app.get("/api/switch-embed-model/status")
async def switch_embed_model_status():
    """The K13's embedding model, as this server sees it."""
    emb = await asyncio.to_thread(refresh_remote_embed)
    return {
        "switch_status": {"state": "ready" if emb["ok"] else "error", "model": emb.get("model"), "error": emb.get("error")},
        "current_model": emb.get("model"),
        "embed_loaded": emb["ok"],
        "embed_hardware": f"K13 {emb.get('hardware') or ''}".strip() if emb["ok"] else "not reachable",
        "remote": True,
    }


@app.post("/api/embeddings")
async def ollama_embeddings(req: OllamaEmbedRequest):
    """Ollama-compatible single embedding, computed by the K13."""
    query = req.prompt or (req.input if isinstance(req.input, str) else req.input[0] if req.input else "")
    if not query:
        raise HTTPException(status_code=400, detail="Missing prompt or input text.")
    vecs = await asyncio.to_thread(embed_many, [query])
    return {"embedding": vecs[0]}


@app.post("/api/count_tokens")
async def api_count_tokens(req: CountTokensRequest):
    """Exact prompt size in the chat model's own tokens (chat template included), from llama-server's tokenizer.
    The portal uses it to fit the excerpts to the Prompt Token Allowance."""
    if not llama.alive():
        return {"tokens": None, "exact": False, "model": current_llm_repo}
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    try:
        prompt = await asyncio.to_thread(format_chat_prompt, msgs)
        n = await asyncio.to_thread(llama.count_tokens, prompt)
    except requests.RequestException as e:
        return {"tokens": None, "exact": False, "model": current_llm_repo, "error": str(e)}
    return {"tokens": n, "exact": True, "model": current_llm_repo}


@app.post("/api/chat")
async def ollama_chat(req: OllamaChatRequest):
    """Ollama-compatible chat, answered by llama-server."""
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    prompt, n_prompt, n_new = await asyncio.to_thread(prepare, msgs)
    if req.stream:
        return stream_answer(loaded_chat_model(), prompt, n_prompt, n_new, "message")
    model = loaded_chat_model()
    text, stats = await asyncio.to_thread(answer_once, prompt, n_prompt, n_new)
    return {"model": model, "requested_model": req.model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "message": {"role": "assistant", "content": text}, "done": True, **stats}


@app.post("/api/generate")
async def ollama_generate(req: OllamaGenerateRequest):
    """Ollama-compatible single-prompt generation, answered by llama-server."""
    msgs = ([{"role": "system", "content": req.system}] if req.system else []) + [{"role": "user", "content": req.prompt}]
    prompt, n_prompt, n_new = await asyncio.to_thread(prepare, msgs)
    if req.stream:
        return stream_answer(loaded_chat_model(), prompt, n_prompt, n_new, "response")
    model = loaded_chat_model()
    text, stats = await asyncio.to_thread(answer_once, prompt, n_prompt, n_new)
    return {"model": model, "requested_model": req.model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "response": text, "done": True, **stats}


# ------------------------------------------------------------------------------
# OpenAI-compatible endpoints (/v1/*)
# ------------------------------------------------------------------------------
@app.get("/v1/models")
async def openai_models():
    return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "k13"} for m in active_models_metadata]}

@app.post("/api/embed")
async def ollama_embed(req: OllamaEmbedRequest):
    """Ollama batch embed endpoint, computed by the K13."""
    inputs = req.input or ([req.prompt] if req.prompt else [])
    if isinstance(inputs, str):
        inputs = [inputs]
    results = await asyncio.to_thread(embed_many, list(inputs))
    return {"model": remote_embed.get("model") or req.model, "embeddings": results}


@app.post("/v1/embeddings")
async def openai_embeddings(req: OpenAIEmbeddingRequest):
    inputs = [req.input] if isinstance(req.input, str) else req.input
    vecs = await asyncio.to_thread(embed_many, list(inputs))
    return {
        "object": "list",
        "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)],
        "model": remote_embed.get("model") or req.model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("SERVER_HOST", "127.0.0.1")
    port = int(os.getenv("SERVER_PORT", "11434"))
    logger.info(f"Starting the K13 AI server on {host}:{port}...")
    uvicorn.run(app, host=host, port=port, log_level="info")
