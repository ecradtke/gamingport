"""k13ctl Services page: a card per K13 service (status, uptime, memory, controls) and a log panel."""
import hmac
import html
import os
import time
from datetime import datetime
from urllib.parse import urlparse

import requests
import streamlit as st

from k13_services import BY_KEY, control, format_bytes, service_status, unit_logs
from k13_theme import apply_theme, icon, page_title, top_nav

st.set_page_config(page_title="K13 AI Hub | Services", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")
apply_theme()
top_nav()

AI_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
EMBED_URL = os.getenv("EMBED_URL", "").rstrip("/")
CONTROLS_ON = os.getenv("SERVICE_CONTROLS", "on").strip().lower() not in ("off", "0", "false", "no")
CONTROLS_PIN = os.getenv("SERVICE_CONTROLS_PIN", "").strip()
esc = html.escape


def port_of(url: str, default: str) -> str:
    try:
        return str(urlparse(url).port or default)
    except ValueError:
        return default


# Static facts per card: the two local services, then the two K13 services this PC depends on
CARDS = {
    "ai": {"title": "AI Server (llama.cpp on CUDA)", "port": port_of(AI_URL, "11434"), "mem": "GPU VRAM / System RAM",
           "hw": "NVIDIA GPU",
           "desc": "FastAPI server: chat via llama.cpp llama-server on the NVIDIA GPU; embedding calls forwarded to the K13"},
    "web": {"title": "K13 Chat Portal", "port": str(st.get_option("server.port") or 8501), "mem": "Python Runtime", "hw": "Web",
            "desc": "Streamlit web interface for chat, search, telemetry & model switching"},
    "qdrant": {"title": "Qdrant on the K13", "port": port_of(QDRANT_URL, "6333"), "mem": "on the K13", "hw": "K13 (LAN)",
               "desc": f"The K13's vector database ({QDRANT_URL}), kept up to date by the K13's RSS sync"},
    "k13-embed": {"title": "Embeddings on the K13", "port": port_of(EMBED_URL, "11434"), "mem": "on the K13", "hw": "K13 NPU (LAN)",
                  "desc": f"The K13's AI server ({EMBED_URL or 'EMBED_URL not set'}) turns each question into a search vector"},
}


# ------------------------------------------------------------------------------ health probes
def probe_health(key: str):
    try:
        if key == "qdrant":
            r = requests.get(f"{QDRANT_URL}/healthz", timeout=3)
            return r.ok, "healthz OK" if r.ok else f"HTTP {r.status_code}"
        if key == "k13-embed":
            if not EMBED_URL:
                return False, "EMBED_URL / K13_HOST not set in .env"
            d = requests.get(f"{EMBED_URL}/healthz", timeout=5).json()
            return bool(d.get("embed_loaded")), f"embeddings {'loaded' if d.get('embed_loaded') else 'NOT loaded'} on {d.get('embed_hardware', '?')}"
        if key == "ai":
            r = requests.get(f"{AI_URL}/healthz", timeout=5)
            if not r.ok:
                return False, f"HTTP {r.status_code} (still loading models?)"
            d = r.json()
            model = str(d.get("current_model", "")).split("/")[-1]
            return True, f"{d.get('status', 'ok')} · LLM {d.get('llm_hardware', '?')} {model} · embeddings {d.get('embed_hardware', '?')}"
    except requests.RequestException:
        url = {"ai": AI_URL, "qdrant": QDRANT_URL, "k13-embed": EMBED_URL}.get(key, "")
        return False, f"Live probe {url}/healthz: fetch failed" + ("" if key == "ai" else " (K13 off, or its firewall?)")
    except ValueError:
        return False, "bad health response"
    return None


def pill(s: dict) -> str:
    state = s.get("state", "unknown")
    if state == "remote":
        return '<span class="k-pill idle"><span class="k-dot idle"></span>on the K13</span>'
    if state == "not-installed":
        return '<span class="k-pill idle"><span class="k-dot idle"></span>not installed</span>'
    label = {"active": "active", "activating": "restarting", "inactive": "inactive", "failed": "failed"}.get(state, state)
    if s.get("task_state") == "Disabled":
        label = "disabled"
    cls = {"active": "on", "failed": "off", "inactive": "off", "activating": "wait"}.get(state, "idle")
    return f'<span class="k-pill {cls}"><span class="k-dot {cls}"></span>{esc(label)}</span>'


# ------------------------------------------------------------------------------ heading + smoke test
head_l, head_r = st.columns([4, 1.3], vertical_alignment="center")
with head_l:
    page_title("server", "Services: this NVIDIA PC + the K13 (k13ctl)",
               "The AI server and portal run on this PC, supervised by k13ctl. Qdrant and embeddings run on the K13 "
               "and are managed there.")
with head_r:
    run_smoke = st.button(":material/terminal: Run Live Smoke Test (k13ctl test)", type="primary", use_container_width=True)


def smoke_test() -> list[str]:
    """Same checks as `k13ctl test`: one embedding (via the K13) and one short generation on the NVIDIA GPU."""
    out = [f"[{datetime.now():%H:%M:%S}] k13ctl test against {AI_URL}"]
    try:
        t0 = time.perf_counter()
        r = requests.post(f"{AI_URL}/api/embeddings", json={"prompt": "High-NA EUV lithography"}, timeout=60)
        r.raise_for_status()
        out.append(f"[ok] Embedding test: vector dimensions {len(r.json()['embedding'])} ({time.perf_counter() - t0:.2f}s)")
    except Exception as e:
        out.append(f"[!] Embedding test failed: {e}")
    try:
        t0 = time.perf_counter()
        r = requests.post(f"{AI_URL}/api/generate", json={"prompt": "Reply with the single word: ready", "stream": False},
                          timeout=180)
        r.raise_for_status()
        out.append(f"[ok] Chat test: {r.json()['response'].strip()[:200]!r} ({time.perf_counter() - t0:.1f}s)")
    except Exception as e:
        out.append(f"[!] Chat test failed: {e}")
    return out


if run_smoke:
    with st.spinner("Running smoke test (embedding + short generation)..."):
        st.session_state.smoke = smoke_test()
if st.session_state.get("smoke"):
    st.code("\n".join(st.session_state.smoke), language=None)

# ------------------------------------------------------------------------------ controls gate
unlocked = CONTROLS_ON and (not CONTROLS_PIN or st.session_state.get("svc_unlocked", False))
if not CONTROLS_ON:
    st.info("Controls are turned off (SERVICE_CONTROLS=off in .env). Use scripts\\k13ctl on the server instead.")
elif not unlocked:
    pin = st.text_input("Enter the service-control PIN (SERVICE_CONTROLS_PIN in .env) to enable the buttons", type="password")
    if pin:
        if hmac.compare_digest(pin.encode(), CONTROLS_PIN.encode()):
            st.session_state.svc_unlocked = True
            st.rerun()
        else:
            st.error("Wrong PIN.")

flash = st.session_state.pop("svc_flash", None)
if flash:
    (st.success if flash[0] else st.error)(flash[1])

pending = st.session_state.get("svc_pending")
if pending and unlocked:
    svc, action = BY_KEY[pending[0]], pending[1]
    warn = ""
    if svc.key == "web":
        warn = " The page will disconnect for a few seconds and reconnect on its own."
    elif svc.key == "ai" and action in ("stop", "restart"):
        warn = " Chat stops working until the model finishes loading into VRAM again."
    label = action
    st.warning(f"{label.capitalize()} **{svc.name}**?{warn}")
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button(f"Yes, {label}", type="primary", use_container_width=True, key="svc_confirm"):
        st.session_state.svc_pending = None
        st.session_state.svc_flash = control(svc.key, action)
        st.rerun()
    if c2.button("Cancel", use_container_width=True, key="svc_cancel"):
        st.session_state.svc_pending = None
        st.rerun()


def ask(key: str, action: str):
    # The confirm box and log panel live outside the auto-refresh fragment, so rerun the whole page.
    st.session_state.svc_pending = (key, action)
    st.rerun(scope="app")


def view_logs(key: str):
    st.session_state.log_svc = key
    st.rerun(scope="app")


# ------------------------------------------------------------------------------ service cards
st.session_state.setdefault("log_svc", "ai")
tb_l, tb_r = st.columns([5, 1.2], vertical_alignment="center")
with tb_r:
    auto = st.toggle("Auto-refresh cards (10 s)", value=False, key="svc_auto")


@st.fragment(run_every=10 if auto else None)
def service_grid():
    keys = list(CARDS)
    statuses = {k: service_status(k) for k in keys}
    for row in range(0, len(keys), 2):
        cols = st.columns(2, gap="medium")
        for col, key in zip(cols, keys[row:row + 2]):
            svc, s, meta = BY_KEY[key], statuses[key], CARDS[key]
            active = s.get("state", "")
            mem = format_bytes(s.get("memory")) or meta["mem"]
            cadence = meta["port"]
            if svc.remote:
                up = "managed on the K13"
            else:
                up = s.get("uptime") or ("Unknown" if active != "active" else "just started")
            health = probe_health(key)
            extra = []
            if "error" in s:
                extra.append(esc(s["error"]))
            if s.get("last_exit") not in (None, 0):
                extra.append(f"Last exit code: {esc(str(s['last_exit']))}")
            if s.get("restarts"):
                extra.append(f"Auto-restarts: {esc(str(s['restarts']))}")
            if health:
                extra.append(f'<span class="k-dot {"on" if health[0] else "off"}" style="width:7px;height:7px"></span> '
                             f'{esc(health[1])}')
            with col:
                with st.container(key=f"card_{key}"):
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px">'
                        f'<div><b style="font-size:1.02rem">{esc(meta["title"])}</b><span class="k-unit">{esc(svc.unit)}</span>'
                        f'<div style="color:#94a3b8;font-size:.84rem;margin-top:6px">{esc(meta["desc"])}</div></div>{pill(s)}</div>'
                        f'<div class="k-grid">'
                        f'<div><div class="l">Port / Cadence</div><div class="v">{esc(cadence)}</div></div>'
                        f'<div><div class="l">Uptime</div><div class="v">{esc(up)}</div></div>'
                        f'<div><div class="l">Memory</div><div class="v">{esc(mem)}</div></div>'
                        f'<div><div class="l">Target Hardware</div><div class="v">{esc(meta["hw"])}</div></div></div>'
                        + (f'<div class="k-sub" style="margin:6px 2px 4px">{"<br>".join(extra)}</div>' if extra else ""),
                        unsafe_allow_html=True)
                    b = st.columns([1.3, 1.2, 1, 1], vertical_alignment="center")
                    if not svc.remote and b[0].button(":material/terminal: View Logs", key=f"logs_{key}",
                                                      type="primary" if st.session_state.log_svc == key else "secondary"):
                        view_logs(key)
                    if "restart" in svc.actions:
                        if b[2].button(":material/refresh: Restart", key=f"btn_{key}_restart", disabled=not unlocked,
                                       use_container_width=True):
                            ask(key, "restart")
                    toggle_action = "stop" if active in ("active", "activating") else "start"
                    if toggle_action in svc.actions:
                        with b[3].container(key=f"{'stop' if toggle_action == 'stop' else 'go'}_{key}"):
                            if st.button(":material/stop: Stop" if toggle_action == "stop" else ":material/play_arrow: Start",
                                         key=f"btn_{key}_{toggle_action}", disabled=not unlocked, use_container_width=True):
                                ask(key, toggle_action)
    st.caption(f"Updated {datetime.now().strftime('%H:%M:%S')}. Actions run in the background (k13ctl) and return right away. "
               "The portal can only control the services listed here.")


service_grid()

# ------------------------------------------------------------------------------ log panel
st.write("")
with st.container(key="card_logs"):
    log_unit = BY_KEY[st.session_state.log_svc].journal_unit   # a k13win service key, e.g. "ai"
    lc = st.columns([3.2, 1, 1, 1.1, 0.5], vertical_alignment="center")
    n_lines = lc[1].selectbox("Lines", [50, 100, 200, 500, 1000], index=1, label_visibility="collapsed", key="log_n")
    level = lc[2].selectbox("Level", ["all", "warning", "err"], index=0, label_visibility="collapsed",
                            key="log_level", help="Only lines that look like warnings / errors")
    live = lc[3].checkbox("Live stream", value=False, key="log_live", help="Re-read the log every 5 seconds")
    lc[4].button(":material/refresh:", key="log_refresh", help="Refresh now")
    lvl = "" if level == "all" else f" ({level} lines)"
    lc[0].markdown(f'<div class="mono" style="display:flex;align-items:center;gap:8px;font-size:.88rem">'
                   f'{icon("terminal", "#34d399", 16)}logs\\{esc(log_unit)}.log, last {n_lines}{esc(lvl)}</div>',
                   unsafe_allow_html=True)

    @st.fragment(run_every=5 if live else None)
    def log_view():
        st.code(unit_logs(log_unit, n_lines, "" if level == "all" else level), language=None, line_numbers=True,
                height=420)

    log_view()
    st.caption(f"To follow logs in a terminal: scripts\\k13ctl logs {log_unit}")
