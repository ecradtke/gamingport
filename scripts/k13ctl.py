"""Control the K13 Chat services on the NVIDIA gaming PC.

    k13ctl status
    k13ctl {start|stop|restart} {ai|web|all}
    k13ctl logs {ai|web} [lines]   follow live in a console; piped, print the last lines
    k13ctl test            wait for the chat model, then embedding (via the K13) + chat smoke tests
    k13ctl k13             check the link to the K13: Qdrant collection and embedding server
    k13ctl gpu             NVIDIA GPU: VRAM, load, temperature (nvidia-smi)
    k13ctl mem             memory per process (RAM + VRAM), leftover llama-servers
    k13ctl probe [--sizes 4000,12000]   chat answers at several prompt sizes (does the context fit in VRAM?)

The RSS sync, Qdrant, the embedding model, backups and reports run on the K13, not here.
Run it as scripts\\k13ctl.cmd (uses the project's .venv).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13win as k  # noqa: E402

ALL = list(k.START_ORDER)


def usage(code: int = 1):
    print(__doc__.strip())
    sys.exit(code)


def targets(name: str):
    if name == "all":
        return ALL
    if name not in k.SERVICES:
        sys.exit(f"[!] unknown service '{name}' ({'|'.join(ALL)}|all)")
    return [name]


def _get(url: str, timeout: float):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def health_line(cfg) -> None:
    print("\n--- health ---")
    try:
        d = _get(f"http://127.0.0.1:{cfg.ai_port}/healthz", 20)
        print(f"ai      : {d.get('status')} | chat: {d.get('llm_pipeline')} on {d.get('llm_hardware')} "
              f"({d.get('llm_device_name') or '?'}, layers {d.get('llm_gpu_layers') or '?'}) "
              f"{d.get('current_model')} ctx {d.get('llm_max_context')}")
        sw = d.get("model_switch") or {}
        print(f"          chat model {sw.get('state')} {sw.get('error') or ''}")
        if d.get("embed_loaded"):
            print(f"          embeddings: {d.get('embed_model') or '?'} on the {d.get('embed_hardware')} ({d.get('embed_url')})")
        else:
            print(f"[!] embeddings from the K13 not available: {d.get('embed_error')}  (scripts\\k13ctl k13)")
    except Exception:
        print("ai      : not responding yet (starting or loading the model: scripts\\k13ctl logs ai)")


def cmd_status() -> None:
    cfg = k.load_config()
    for key in ALL:
        s = k.status(key, cfg)
        mem = f"{s['memory'] / 2**20:,.0f} MB" if s.get("memory") else ""
        extra = s.get("error") or (f"last exit {s['last_exit']}" if s["state"] == "failed" else "")
        print(f"{key:9s} {s['state']:13s} {('pid ' + str(s['pid'])) if s['pid'] else '':11s} {s['uptime']:9s} {mem:>10s}  {extra}")
        if s["state"] == "failed":
            errs = k.tail(k.log_path(key), 3, "err")
            if errs:
                print(f"{'':9s} last error: {errs[-1].strip()[:200]}   (more: scripts\\k13ctl logs {key} 60)")
    h = k.task_info(k.TASK_HUB)
    if "error" not in h:
        print(f"{'autostart':9s} {h.get('state', '?'):13s} (Task Scheduler '{k.TASK_HUB}', at logon)")
    health_line(cfg)


def cmd_k13() -> int:
    """Can this PC reach the K13's Qdrant and embedding server? Prints a fix for each failure."""
    cfg = k.load_config()
    q, emb = k.qdrant_url(cfg), k.embed_url(cfg)
    coll = cfg.env.get("QDRANT_COLLECTION", "rss_articles")
    if not q or not emb:
        print("[!] K13_HOST is not set in .env: put the K13's LAN address there (e.g. K13_HOST=192.168.4.50).")
        return 1
    ok = True
    print(f"[*] Qdrant on the K13: {q}")
    try:
        info = _get(f"{q}/collections/{coll}", 5).get("result") or {}
        vec = ((info.get("config") or {}).get("params") or {}).get("vectors") or {}
        size = vec.get("size") if isinstance(vec, dict) else None
        print(f"    OK: collection '{coll}', {info.get('points_count', '?')} points, {size or '?'} dims")
    except Exception as e:
        ok = False
        print(f"[!] {e}\n    Fix: on the K13 set QDRANT_BIND=0.0.0.0 in .env, run scripts\\install.cmd -OpenFirewall "
              f"(or allow TCP 6333), then scripts\\k13ctl restart qdrant. Check K13_HOST / QDRANT_URL in this .env.")
    print(f"[*] Embedding server on the K13: {emb}")
    try:
        h = _get(f"{emb}/healthz", 10)
        print(f"    OK: embeddings {'loaded' if h.get('embed_loaded') else 'NOT loaded'} on the K13's {h.get('embed_hardware')}")
        ok &= bool(h.get("embed_loaded"))
    except Exception as e:
        ok = False
        print(f"[!] {e}\n    Fix: on the K13 set OV_HOST=0.0.0.0 in .env, allow TCP 11434 in its firewall "
              f"(netsh advfirewall firewall add rule name=\"K13 AI\" dir=in action=allow protocol=TCP localport=11434), "
              f"then scripts\\k13ctl restart openvino. Check K13_HOST / EMBED_URL in this .env.")
    return 0 if ok else 1


def cmd_gpu() -> int:
    sys.path.insert(0, str(k.BASE_DIR / "ai"))
    import nvidia  # noqa: E402
    gpus = nvidia.nvidia_smi(max_age=0)
    if not gpus:
        print("[!] nvidia-smi found no NVIDIA GPU. Install the NVIDIA driver (nvidia.com/drivers) and reboot; "
              "scripts\\diagnose-gpu.cmd shows more.")
        return 1
    for g in gpus:
        print(f"GPU {g['index']}: {g['name']}  driver {g['driver']}  VRAM {g['vram_used_mb']:.0f}/{g['vram_total_mb']:.0f} MB  "
              f"load {g['util_pct']:.0f}%  {g['temp_c']:.0f} C  {g['power_w'] or 0:.0f} W")
    return 0


def cmd_logs(key: str, lines: int) -> None:
    path = k.log_path(key)
    if not path.exists():
        sys.exit(f"[!] no log yet: {path}")
    for line in k.tail(path, lines):
        print(line)
    if not sys.stdout.isatty():
        return
    with open(path, "rb") as f:   # follow, like journalctl -f
        f.seek(0, os.SEEK_END)
        try:
            while True:
                chunk = f.read()
                if chunk:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                else:
                    if path.stat().st_size < f.tell():   # rotated
                        f.seek(0)
                    time.sleep(0.5)
        except KeyboardInterrupt:
            pass


def run_py(script: str, *args: str) -> int:
    cfg = k.load_config()
    py = cfg.py if cfg.py.exists() else Path(sys.executable)
    return subprocess.call([str(py), str(k.BASE_DIR / script), *args],
                           env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})


def main(argv) -> int:
    if not argv:
        argv = ["status"]
    cmd, rest = argv[0], argv[1:]
    if cmd in ("-h", "--help", "help"):
        usage(0)
    if cmd == "status":
        cmd_status()
    elif cmd in ("start", "stop", "restart"):
        if not rest:
            usage()
        ok_all = True
        for key in targets(rest[0]):
            ok, msg = getattr(k, cmd)(key)
            ok_all &= ok
            print(("[+] " if ok else "[!] ") + msg)
        return 0 if ok_all else 1
    elif cmd == "logs":
        if not rest:
            usage()
        cmd_logs(targets(rest[0])[0], int(rest[1]) if len(rest) > 1 else 100)
    elif cmd == "_supervise":           # internal: what start() launches in the background
        return k.supervise(rest[0])
    elif cmd == "_stop":                # internal: stop a service only
        ok, msg = k.stop(targets(rest[0])[0])
        print(msg)
        return 0 if ok else 1
    elif cmd == "test":
        cfg = k.load_config()
        return run_py("ai/smoke_test.py", "--url", f"http://127.0.0.1:{cfg.ai_port}", *rest)
    elif cmd == "k13":
        return cmd_k13()
    elif cmd == "gpu":
        return cmd_gpu()
    elif cmd == "mem":
        return run_py("ai/mem_report.py", k.load_config().ai_port)
    elif cmd == "probe":
        cfg = k.load_config()
        return run_py("ai/chat_probe.py", "--url", f"http://127.0.0.1:{cfg.ai_port}", *rest)
    else:
        usage()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
