"""Tiny JSON disk cache so repeated runs don't burn search/LLM quota."""
import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Optional

from app.config import CACHE_DIR, CACHE_TTL_DAYS


def _path(namespace: str, key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    folder = Path(CACHE_DIR) / namespace
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{digest}.json"


def cache_get(namespace: str, key: str) -> Optional[object]:
    """Return the cached JSON value, or None if missing/expired/corrupt."""
    path = _path(namespace, key)
    if not path.exists():
        return None
    age_days = (time.time() - path.stat().st_mtime) / 86400
    if age_days > CACHE_TTL_DAYS:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def cache_set(namespace: str, key: str, value: object) -> None:
    _path(namespace, key).write_text(json.dumps(value), encoding="utf-8")


def cached(namespace: str, key: str, producer: Callable[[], object]):
    """Return cached JSON-serialisable value for key, or compute and store it."""
    hit = cache_get(namespace, key)
    if hit is not None:
        return hit
    value = producer()
    if value:  # don't cache empty results (likely a transient failure)
        cache_set(namespace, key, value)
    return value
