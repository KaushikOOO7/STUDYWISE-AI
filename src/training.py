from contextlib import contextmanager
import fcntl
import os
import subprocess
import sys
from datetime import datetime, timezone

from .artifacts import read_json
from .config import MODELS_DIR, ROOT, TRAINING_LOCK_PATH, TRAINING_STATE_PATH


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def training_lock(path=None):
    path = path or TRAINING_LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def training_status() -> dict:
    with training_lock() as free:
        status = read_json(TRAINING_STATE_PATH)
        if not free:
            return {**status, "status": "running"}
        if status.get("status") == "running":
            return {**status, "status": "failed", "phase": "The previous training process ended before publishing a result."}
        return status


def start_training() -> subprocess.Popen:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with (MODELS_DIR / "training.log").open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "train.py"), "--retrain"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
