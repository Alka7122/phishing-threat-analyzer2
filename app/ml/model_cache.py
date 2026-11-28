"""Cache trusted local artifacts, refreshing when the file changes."""

from functools import lru_cache
from pathlib import Path
import pickle
from threading import RLock

import joblib


_LOCK = RLock()


@lru_cache(maxsize=4)
def _load_bundle(path, modified_ns, size, validate):
    # joblib/pickle can execute code: only load artifacts from trusted sources.
    bundle = joblib.load(path)
    validate(bundle)
    return bundle


def load_model_bundle(path, validate):
    path = Path(path).resolve()
    stat = path.stat()
    try:
        with _LOCK:
            return _load_bundle(path, stat.st_mtime_ns, stat.st_size, validate)
    except (EOFError, pickle.UnpicklingError, ImportError, AttributeError, KeyError, TypeError) as error:
        raise ValueError("The saved model could not be loaded. Retrain it in this environment.") from error


def clear_model_cache():
    with _LOCK:
        _load_bundle.cache_clear()
