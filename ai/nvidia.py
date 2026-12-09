"""NVIDIA telemetry for the AI server: live VRAM, load, temperature and power from nvidia-smi.

nvidia-smi ships with every NVIDIA driver (Windows and Linux), so this needs no extra Python packages. It is
read-only and cached for a few seconds, because /healthz is polled by the portal.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("ai-server.nvidia")
IS_WIN = os.name == "nt"
_NO_WINDOW = 0x08000000 if IS_WIN else 0



_smi_cache: Dict[str, Any] = {"t": 0.0, "val": None}
_smi_lock = threading.Lock()


def nvidia_smi(max_age: float = 5.0) -> Optional[List[Dict[str, Any]]]:
    """Live per-GPU figures from nvidia-smi (cached a few seconds): name, driver, VRAM used/total, utilisation,
    temperature and power. None when nvidia-smi is not installed (it ships with the NVIDIA driver)."""
    with _smi_lock:
        if time.time() - _smi_cache["t"] < max_age:
            return _smi_cache["val"]
        exe = shutil.which("nvidia-smi")
        if not exe and IS_WIN:
            cand = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
            exe = cand if os.path.isfile(cand) else None
        val = None
        if exe:
            fields = "index,name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
            try:
                out = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW).stdout
                val = []
                for line in out.strip().splitlines():
                    p = [x.strip() for x in line.split(",")]
                    if len(p) < 8:
                        continue

                    def num(x):
                        try:
                            return float(x)
                        except ValueError:
                            return None
                    val.append({"index": int(p[0]), "name": p[1], "driver": p[2], "vram_used_mb": num(p[3]),
                                "vram_total_mb": num(p[4]), "util_pct": num(p[5]), "temp_c": num(p[6]),
                                "power_w": num(p[7])})
            except Exception as e:
                logger.debug(f"nvidia-smi failed: {e}")
                val = None
        _smi_cache.update(t=time.time(), val=val)
        return val


def gpu_process_mb(pid: Optional[int]) -> Optional[float]:
    """VRAM one process holds, from nvidia-smi's compute-apps list. On Windows (WDDM) the driver often reports
    no per-process figure; then this returns None and the caller falls back to the Windows GPU counters."""
    if not pid:
        return None
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW).stdout
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 2 and p[0] == str(pid):
                try:
                    return float(p[1])
                except ValueError:
                    return None
    except Exception:
        pass
    return None
