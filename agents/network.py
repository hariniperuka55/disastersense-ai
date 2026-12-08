"""
Tiny helper: are we online? Set NETWORK_MODE=offline in .env to practise offline mode.
"""
import os
import socket
import time

from dotenv import load_dotenv

load_dotenv()
_cache = {"time": 0.0, "value": True}


def is_online():
    mode = os.getenv("NETWORK_MODE", "auto").lower()      # auto | online | offline
    if mode == "offline":
        return False
    if mode == "online":
        return True
    if time.time() - _cache["time"] < 10:                  # do not re-check every second
        return _cache["value"]
    online = False
    for host, port in [("1.1.1.1", 53), ("8.8.8.8", 53), ("1.1.1.1", 443)]:
        try:
            socket.create_connection((host, port), timeout=1.5).close()
            online = True
            break
        except OSError:
            continue
    _cache.update(time=time.time(), value=online)
    return online