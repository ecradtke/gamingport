"""Model Switcher page: NVIDIA GPU status, curated GGUF chat models (llama.cpp CUDA), the K13 link and memory controls."""
import html
import os
import time
from datetime import datetime

import pandas as pd

import requests
import streamlit as st

from k13_config import env_value
from k13_models import (CATEGORY_LABELS, CURATED_LLMS, EMBED_DIMS, local_models, model_label, request_switch,
                        switch_status)
from k13_theme import apply_theme, page_title, section, server_health, status_card, top_nav

st.set_page_config(page_title="K13 AI Hub | Model Switcher", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")
apply_theme()
top_nav()

AI_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_LLM_MODEL = os.getenv("DEFAULT_MODEL", "Qwen/Qwen3-8B-GGUF:Q4_K_M")
esc = html.escape

page_title("cpu", "NVIDIA GPU: llama.cpp (CUDA)",
           "Chat models run in llama.cpp (llama-server, GGUF) on this PC's NVIDIA GPU. Search uses the K13: its "
           "embedding model turns the question into a vector and its Qdrant finds the articles.")

server_health.clear()  # this page should always show the live state
h = server_health(AI_URL) or {}
current, state, error = switch_status(AI_URL, "llm", DEFAULT_LLM_MODEL)
current_embed, _, _ = switch_status(AI_URL, "embed", "BAAI/bge-base-en-v1.5")
details = h.get("device_details") or {}


@st.cache_data(ttl=60, show_spinner="Scanning model folders...")
def _local_inventory(base: str):
    return local_models(base)


inventory, inventory_error = _local_inventory(AI_URL) if h else (None, "AI server offline")
local = (inventory or {}).get("models") or []
downloaded_ids = {m["switch_id"] for m in local if m.get("switch_id")}
flash = st.session_state.pop("mdl_flash", None)
if flash:
    (st.success if flash[0] else st.error)(flash[1])

# ------------------------------------------------------------------------------ hardware cards
c1, c2, c3 = st.columns(3, gap="medium")
llm_dev = h.get("llm_hardware", "?")
gpu = (h.get("gpus") or [{}])[0]
with c1:
    if not h:
        st.markdown(status_card("NVIDIA GPU", "Server offline", f"No answer from {esc(AI_URL)}/healthz",
                                "off", "cpu"), unsafe_allow_html=True)
    else:
        on_gpu = h.get("llm_loaded") and str(llm_dev).startswith("GPU")
        value = "Active & Hosting LLM" if on_gpu else (f"LLM on {esc(llm_dev)}" if h.get("llm_loaded") else "LLM not loaded")
        ctx = h.get("llm_max_context")
        vram = (f"<br>VRAM: {gpu['vram_used_mb'] / 1024:.1f} / {gpu['vram_total_mb'] / 1024:.1f} GB · load "
                f"{gpu.get('util_pct') or 0:.0f}% · {gpu.get('temp_c') or 0:.0f} °C"
                if gpu.get("vram_total_mb") else "")
        sub = (f"Device: {esc(str(h.get('llm_device_name') or gpu.get('name') or 'GPU'))}<br>Model: {esc(model_label(current))}"
               f"{f' · {int(ctx):,} tok context' if ctx else ''}<br>"
               f"Engine: {esc(h.get('llm_pipeline', 'llama.cpp'))} · layers on GPU {esc(str(h.get('llm_gpu_layers') or '?'))}"
               f"{vram}")
        if h.get("llm_fallback_reason"):
            sub += f"<br>Fallback: {esc(str(h['llm_fallback_reason'])[:120])}"
        st.markdown(status_card("NVIDIA GPU", value, sub, "on" if on_gpu else "wait", "cpu"), unsafe_allow_html=True)
with c2:
    if not h:
        st.markdown(status_card("K13 Embeddings + Qdrant", "Server offline", "", "off", "cpu", "#c084fc"),
                    unsafe_allow_html=True)
    else:
        ok = bool(h.get("embed_loaded"))
        dims = EMBED_DIMS.get(current_embed)
        sub = (f"Model: {esc(str(current_embed or '?').split('/')[-1])}" + (f" ({dims} dims)" if dims else "") +
               f"<br>On the K13's {esc(str(h.get('embed_hardware') or '?').replace('K13 ', ''))}"
               f"<br>{esc(str(h.get('embed_url') or 'EMBED_URL not set'))}")
        if not ok and h.get("embed_error"):
            sub += f"<br>{esc(str(h['embed_error'])[:160])}"
        st.markdown(status_card("K13 Embeddings + Qdrant", "Connected" if ok else "K13 not reachable", sub,
                                "on" if ok else "off", "cpu", "#c084fc"), unsafe_allow_html=True)
with c3:
    allow_cpu = env_value("SWITCH_ALLOW_CPU", "off").lower() in ("on", "1", "true", "yes")
    sub = (f"CPU fallback for large models: <b>{'on' if allow_cpu else 'off'}</b> (SWITCH_ALLOW_CPU in .env)<br>"
           "Off = a model that does not fit entirely in VRAM is rolled back to the current one."
           f"<br>Memory: AI server {h.get('process_rss_mb', '?')} MB · llama-server {h.get('llama_rss_mb') or '?'} MB RAM + "
           f"{(h.get('memory') or {}).get('llama_gpu_mb') or '?'} MB VRAM · free RAM {(h.get('memory') or {}).get('available_mb', '?')} MB")
    st.markdown(status_card("Platform Directive", "llama.cpp CUDA + K13", sub, "", "layers", "#c084fc"), unsafe_allow_html=True)

b2, b1, _ = st.columns([1.6, 1.3, 3])
if llm_dev == "CPU" and b1.button("⚡ Force reload on GPU", use_container_width=True):
    try:
        requests.post(f"{AI_URL}/api/reload", timeout=15)
        time.sleep(1)
    except Exception as e:
        st.session_state.mdl_flash = (False, f"Reload error: {e}")
    st.rerun()
if b2.button("♻️ Reload chat model (frees VRAM / KV cache)", use_container_width=True,
             help="Restarts llama-server with the current chat model, e.g. after a game used the VRAM. "
                  "Takes under a minute; chat is unavailable meanwhile."):
    try:
        with st.spinner("Reloading models..."):
            fr = requests.post(f"{AI_URL}/api/free-memory", params={"reload_models": "true"}, timeout=600).json()
        b, a = fr.get("before") or {}, fr.get("after") or {}
        st.session_state.mdl_flash = (True, (
            f"AI server {b.get('ai_server_rss_mb')} → {a.get('ai_server_rss_mb')} MB · "
            f"llama-server RAM {b.get('llama_rss_mb')} → {a.get('llama_rss_mb')} MB, GPU {b.get('llama_gpu_mb')} → {a.get('llama_gpu_mb')} MB · "
            f"system available {b.get('available_mb')} → {a.get('available_mb')} MB"))
    except Exception as e:
        st.session_state.mdl_flash = (False, f"Reload failed: {e}")
    st.rerun()

# ------------------------------------------------------------------------------ switch state banner
if state == "loading":
    st.info("⏳ Loading a new model. The server returns 503 until it is ready (first download can take several minutes).")
    if st.button("↺ Check status"):
        st.rerun()
elif state == "error" and error:
    st.error(f"❌ Last switch failed: {error}")

# ------------------------------------------------------------------------------ curated models
hl, hr = st.columns([4, 1.2], vertical_alignment="bottom")
with hl:
    section("zap", "Curated GGUF Chat Models (llama.cpp)")
    vram_gb = (gpu.get("vram_total_mb") or 0) / 1024
    st.caption("Q4_K_M GGUF models from Hugging Face, run by llama.cpp on the NVIDIA GPU. The first switch to a "
               "model downloads it. A model that does not fit in VRAM at its context size is rolled back."
               + (f" Your card has {vram_gb:.0f} GB: models up to about {max(vram_gb - 3.5, 0):.0f} GB fit at 32K."
                  if vram_gb else ""))
hr.markdown(f'<div class="mono" style="text-align:right;font-size:.8rem;color:#94a3b8">Active: '
            f'<b style="color:#7dd3fc">{esc(current.split("/")[-1])}</b></div>', unsafe_allow_html=True)

counts = {k: sum(1 for m in CURATED_LLMS if k in m.categories) for k in CATEGORY_LABELS}
options = ["all"] + list(CATEGORY_LABELS)
fmt = {"all": f"All ({len(CURATED_LLMS)})", **{k: f"{CATEGORY_LABELS[k][0]} ({counts[k]})" for k in CATEGORY_LABELS}}
cat = st.pills("Category", options, default="all", format_func=lambda k: fmt[k], label_visibility="collapsed",
               key="mdl_cat") or "all"
shown = [m for m in CURATED_LLMS if cat == "all" or cat in m.categories]

TAG_CLASS = {"reasoning": "reasoning", "coding": "coding", "general": "general", "heavy": "heavy"}


def do_switch(repo: str):
    st.session_state.mdl_flash = request_switch(AI_URL, repo, "llm")


for i in range(0, len(shown), 2):
    cols = st.columns(2, gap="medium")
    for col, m in zip(cols, shown[i:i + 2]):
        tags = "".join(f'<span class="k-tag {TAG_CLASS[c]}">{CATEGORY_LABELS[c][0]}</span>' for c in m.categories)
        if m.recommended:
            tags += '<span class="k-tag rec">Recommended</span>'
        if m.default:
            tags += '<span class="k-tag rec">Default</span>'
        if m.repo in downloaded_ids:
            tags += '<span class="k-tag general">Downloaded</span>'
        is_active = m.repo == current
        if is_active:
            tags += '<span class="k-tag active">Active</span>'
        with col:
            with st.container(key=f"card_m{i}_{m.repo.replace('/', '_').replace('.', '_').replace(':', '_')}"):
                st.markdown(
                    f'<span class="k-size">~{m.size_gb:g} GB</span>'
                    f'<b style="font-size:1rem">{esc(m.name)} {m.badge}</b>{tags}'
                    f'<div class="mono" style="font-size:.76rem;color:#94a3b8;margin-top:4px">{esc(m.repo)}</div>'
                    f'<div style="font-size:.86rem;color:#cbd5e1;margin:10px 0 12px;min-height:2.6em">{esc(m.desc)}</div>'
                    f'<hr style="border-color:#1c2638;margin:0 0 4px">', unsafe_allow_html=True)
                f1, f2 = st.columns([2.6, 1], vertical_alignment="center")
                f1.markdown(f'<span class="mono" style="font-size:.76rem;color:#64748b">Context: {m.context // 1000}k · '
                            f'{esc(m.params)}</span>', unsafe_allow_html=True)
                f2.button("Active" if is_active else "Switch to Model →", key=f"sw_{m.repo}", type="secondary" if is_active else "primary",
                          disabled=is_active or state == "loading", use_container_width=True, on_click=do_switch, args=(m.repo,))

with st.expander("✏️ Custom Hugging Face repo"):
    custom = st.text_input("Hugging Face GGUF repo", placeholder="<owner>/<model>-GGUF:Q4_K_M",
                           help="Any GGUF repo plus the quantization (Q4_K_M, Q5_K_M, Q8_0, ...) or file name after ':'. "
                                "Models not in the list run with a 16K context.").strip()
    if st.button("Switch to custom model", disabled=not custom or state == "loading"):
        do_switch(custom)
        st.rerun()

# ------------------------------------------------------------------------------ downloaded models (local inventory)
KIND_LABEL = {"chat": "Chat", "embedding": "Embedding", "other": "Other"}


def _gb(n) -> float:
    return round((n or 0) / 1e9, 2)


dl, dr = st.columns([4, 1.2], vertical_alignment="bottom")
with dl:
    section("layers", "Downloaded Models on This Computer")
    st.caption("Every model found on disk, including your own: .gguf files in the GGUF folder or EXTRA_MODEL_DIRS (.env), "
               "and the Hugging Face and llama.cpp caches. Custom .gguf files run with up to a 16K context.")
if dr.button("🔄 Rescan folders", use_container_width=True):
    _local_inventory.clear()
    st.rerun()

if inventory_error:
    st.warning(f"Could not list the downloaded models: {inventory_error}")
elif not local:
    st.info("No downloaded models found in the scanned folders.")
else:
    kinds = [k for k in KIND_LABEL if any(m["kind"] == k for m in local)]
    kfmt = {"all": f"All ({len(local)})",
            **{k: f"{KIND_LABEL[k]} ({sum(1 for m in local if m['kind'] == k)})" for k in kinds}}
    kind = st.pills("Type", ["all"] + kinds, default="all", format_func=lambda k: kfmt[k],
                    label_visibility="collapsed", key="loc_kind") or "all"
    rows = [m for m in local if kind == "all" or m["kind"] == kind]
    rows.sort(key=lambda m: (not m.get("active"), m["kind"], -(m.get("size_bytes") or 0)))
    df = pd.DataFrame([{
        "Active": "✅" if m.get("active") else "",
        "Name": m["name"],
        "Type": KIND_LABEL.get(m["kind"], m["kind"]),
        "Format": m["format"],
        "Quant": m.get("quant") or "",
        "Params": m.get("params") or "",
        "Size (GB)": _gb(m.get("size_bytes")),
        "Context": m.get("context") or m.get("trained_context"),
        "Dims": m.get("dims"),
        "Architecture": m.get("architecture") or "",
        "Source": m["source"],
        "Switchable": "yes" if m.get("switch_id") else "no",
        "Modified": datetime.fromtimestamp(m["modified"]).strftime("%Y-%m-%d") if m.get("modified") else "",
        "Path": m["path"],
    } for m in rows])
    st.dataframe(df, hide_index=True, use_container_width=True,
                 column_config={"Size (GB)": st.column_config.NumberColumn(format="%.2f"),
                                "Context": st.column_config.NumberColumn(format="%d"),
                                "Dims": st.column_config.NumberColumn(format="%d")})
    total = sum(m.get("size_bytes") or 0 for m in local)
    st.caption(f"{len(local)} models · {_gb(total):,.1f} GB on disk · scanned: " + " · ".join(
        f"{f['label']} {'✓' if f['exists'] else '(not found)'}" for f in inventory.get("scanned", [])))
    for err in inventory.get("errors") or []:
        st.warning(err)

    switchable = [m for m in rows if m.get("switch_id") and not m.get("active") and m["kind"] == "chat"]
    if switchable:
        sc1, sc2 = st.columns([3, 1.2], vertical_alignment="bottom")
        pick = sc1.selectbox(
            "Switch to a downloaded model", range(len(switchable)),
            format_func=lambda i: (f"{KIND_LABEL[switchable[i]['kind']]} · {switchable[i]['name']}"
                                   f"{' · ' + switchable[i]['quant'] if switchable[i].get('quant') else ''}"
                                   f" · {_gb(switchable[i].get('size_bytes')):.1f} GB · {switchable[i]['source']}"),
            key="loc_pick")
        chosen = switchable[pick]
        busy = state == "loading"
        if sc2.button("Switch to Model →", type="primary", use_container_width=True, disabled=busy, key="loc_switch"):
            st.session_state.mdl_flash = request_switch(AI_URL, chosen["switch_id"], "llm")
            _local_inventory.clear()
            st.rerun()
        st.caption(f"Switch id: `{chosen['switch_id']}`")

# ------------------------------------------------------------------------------ embedding model (on the K13)
section("brain", "Embedding Model (on the K13)")
st.caption("The K13 indexes the articles into Qdrant with its own embedding model, and this PC asks the K13 to embed "
           "each question with the same model, so the vectors always match. To change the embedding model, switch it "
           f"in the K13's portal (Model Switcher there); its RSS sync re-indexes Qdrant. Current: "
           f"{current_embed or 'unknown (K13 not reachable)'}.")
