"""Persistent naviDJ run history shared by web and CLI processes."""

import fcntl
import json
import os
import stat
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone

HISTORY_MAX = None  # Keep every run; existing JSON remains compatible.
DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "playlist_history.json")


@contextmanager
def _locked(path, exclusive=True, create=True):
    lock_path = path + ".lock"
    if not create and not os.path.exists(lock_path):
        yield
        return
    with open(lock_path, "a+" if create else "r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _read_unlocked(path):
    try:
        with open(path) as file:
            history = json.load(file)
    except FileNotFoundError:
        return []
    if not isinstance(history, list):
        raise ValueError("playlist history must be a JSON list")
    return history


def _write_unlocked(path, history):
    directory = os.path.dirname(path) or "."
    fd, temporary = tempfile.mkstemp(prefix=".playlist-history-", dir=directory, text=True)
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(history, file, indent=2)
        if os.path.exists(path):
            os.chmod(temporary, stat.S_IMODE(os.stat(path).st_mode))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read(path=DEFAULT_FILE, strict=False, create_lock=True):
    with _locked(path, exclusive=False, create=create_lock):
        try:
            return _read_unlocked(path)
        except json.JSONDecodeError:
            if strict:
                raise
            return []


def write(path, history):
    with _locked(path):
        _write_unlocked(path, history)


def append(entry, path=DEFAULT_FILE, max_entries=HISTORY_MAX):
    with _locked(path):
        history = _read_unlocked(path)
        history.append(entry)
        if max_entries is not None:
            history = history[-max_entries:]
        _write_unlocked(path, history)


def set_feedback(entry_id, text, path=DEFAULT_FILE):
    with _locked(path):
        history = _read_unlocked(path)
        for entry in history:
            if entry.get("id") == entry_id:
                entry["feedback"] = {
                    "text": text,
                    "at": datetime.now(timezone.utc).isoformat(),
                }
                _write_unlocked(path, history)
                return entry
    return None
