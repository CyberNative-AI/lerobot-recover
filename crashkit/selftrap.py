"""SIGTRAP to the calling test process, sent only after core dumps are off for it (Linux prctl).

Used by record_crash.py's encoder_close phase. Standard library only, so test_guards.py can test it.

trap(log, record) turns core dumps off with prctl(PR_SET_DUMPABLE, 0) and reads the setting back. If
that works, it writes `record` plus "signal": "SIGTRAP" as one JSON line, flushes it, and sends SIGTRAP
to os.getpid(). If it does not (prctl missing, an error, or the setting reads back as not 0), it sends
no signal: it writes `record` plus "fixture_error" and exits with REFUSED_RC, and run_close.sh fails
that fixture. `ulimit -c 0` alone is not enough, because it does not stop a core_pattern pipe helper.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal

PR_GET_DUMPABLE = 3
PR_SET_DUMPABLE = 4
REFUSED_RC = 86


def dumps_off(libc=None) -> str | None:
    """Turn core dumps off for this process. Returns None if done and read back as 0, else the reason."""
    try:
        if libc is None:
            libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
    except (OSError, AttributeError) as e:
        return f"prctl unavailable: {e}"
    if prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        return f"prctl(PR_SET_DUMPABLE, 0) failed, errno {ctypes.get_errno()}"
    got = prctl(PR_GET_DUMPABLE, 0, 0, 0, 0)
    if got != 0:
        return f"PR_GET_DUMPABLE reads {got} after setting 0"
    return None


def _write(log, line: dict) -> None:
    log.write(json.dumps(line) + "\n")
    log.flush()
    os.fsync(log.fileno())


def trap(log, record: dict, libc=None, kill=os.kill, exit_=os._exit) -> None:
    why = dumps_off(libc)
    if why is not None:
        _write(log, {**record, "fixture_error": f"core dumps not suppressed, no SIGTRAP sent: {why}"})
        exit_(REFUSED_RC)
        return  # reached only with a stand-in exit_
    _write(log, {**record, "signal": "SIGTRAP"})
    kill(os.getpid(), signal.SIGTRAP)
