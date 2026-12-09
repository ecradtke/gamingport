"""Status, logs and start/stop/restart for the K13 Chat services on the NVIDIA PC (for the portal's Services page).

The services are background processes run by scripts/k13win.py (see that file), not systemd units. Qdrant and the
RSS sync run on the K13, so they are shown as remote links, not controlled from here. Everything runs as your own
user, so no admin rule is needed. Only the services in SERVICES can be controlled, and only with the actions listed for each.

Actions are handed to a separate, hidden `k13ctl.py <action> <service>` process and return right away (like
`systemctl --no-block`), so a slow start or a restart of this very portal does not hang the page.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import k13win  # noqa: E402


@dataclass(frozen=True)
class Service:
    key: str
    unit: str               # what the page shows as the service's id
    name: str
    role: str
    actions: tuple[str, ...]
    log_key: str = ""       # k13win service whose log to show
    health: str = ""        # "qdrant", "k13-embed" or "ai": also probe the HTTP health endpoint
    remote: bool = False    # runs on the K13: status comes from its HTTP endpoint only

    @property
    def journal_unit(self) -> str:
        return self.log_key or self.key


# The allowlist. The portal can't stop itself (it would have no page left to start it again from),
# so the portal only offers restart. The K13 cards have no actions: manage those on the K13's own portal.
SERVICES: tuple[Service, ...] = (
    Service("ai", "ai", "AI server (llama.cpp on CUDA)",
            "Chat LLM on the NVIDIA GPU; embeddings forwarded to the K13", ("start", "stop", "restart"), health="ai"),
    Service("web", "web", "Web portal", "This Streamlit portal", ("restart",)),
    Service("qdrant", "K13 qdrant", "Qdrant on the K13", "Vector database (rss_articles), over the LAN", (),
            health="qdrant", remote=True),
    Service("k13-embed", "K13 openvino", "Embeddings on the K13", "BGE embeddings on the K13's NPU, over the LAN", (),
            health="k13-embed", remote=True),
)
BY_KEY = {s.key: s for s in SERVICES}
ALLOWED = frozenset((s.key, a) for s in SERVICES for a in s.actions)
LOG_KEYS = {s.journal_unit for s in SERVICES if not s.remote}


def format_bytes(n) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        return ""
    if n <= 0:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def service_status(key: str) -> dict:
    """{'state': active|activating|inactive|failed|not-installed|remote, 'uptime', 'memory', 'restarts', ...}.
    K13 cards are always 'remote'; the page probes their HTTP health instead."""
    if BY_KEY[key].remote:
        return {"state": "remote", "uptime": "", "memory": None}
    try:
        return k13win.status(BY_KEY[key].unit)
    except Exception as e:  # noqa: BLE001
        return {"state": "unknown", "error": str(e)}


def unit_logs(log_key: str, lines: int = 100, priority: str = "") -> str:
    """Last `lines` lines of an allowlisted service's log (logs/<service>.log)."""
    if log_key not in LOG_KEYS:
        raise ValueError(f"{log_key} is not one of the portal's services")
    lines = max(10, min(int(lines), 2000))
    level = {"err": "err", "warning": "warning"}.get(priority, "")
    path = k13win.log_path(log_key)
    if not path.exists():
        return f"No log yet ({path}). It appears when the service first starts."
    text = "\n".join(k13win.tail(path, lines, level)).strip()
    return text or "No matching lines."


def control(key: str, action: str) -> tuple[bool, str]:
    """Queue an allowlisted action in a separate hidden k13ctl process. Returns (ok, message)."""
    if (key, action) not in ALLOWED:
        return False, f"'{action}' is not allowed for {key}."
    args = [action, key]
    try:
        k13win.spawn_detached(k13win.ctl_argv(*args), cwd=k13win.BASE_DIR, log=k13win.LOG_DIR / "k13ctl.log")
    except OSError as e:
        return False, f"Could not run k13ctl: {e}"
    return True, f"{action.capitalize()} queued for {BY_KEY[key].name}. Details: logs\\k13ctl.log"
