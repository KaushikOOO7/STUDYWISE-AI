import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import joblib
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from .config import ARTIFACT_SCHEMA, CLUSTER_FEATURES, EARLY_WARNING_FEATURES


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_bytes(path: Path, content: bytes) -> None:
    _atomic_write(path, lambda file: file.write(content))


def save_bundle(path: Path, bundle: dict) -> None:
    _atomic_write(path, lambda handle: joblib.dump(bundle, handle, compress=3))


def load_bundle(path: Path, fingerprint: str | None = None) -> dict:
    """Load the locally trained and managed artifact only."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            bundle = joblib.load(path)
        meta = bundle["meta"]
        if meta["schema"] != ARTIFACT_SCHEMA:
            raise ValueError("The saved model schema is out of date.")
        if meta["environment"]["scikit_learn"] != sklearn.__version__:
            raise ValueError("The saved models were trained with a different scikit-learn version.")
        for key in ("regression", "classification"):
            package = bundle[key]
            if package["features"] != EARLY_WARNING_FEATURES or not hasattr(package["pipeline"], "predict"):
                raise ValueError(f"The saved {key} pipeline does not match the feature schema.")
        cluster = bundle["clustering"]
        if cluster["features"] != CLUSTER_FEATURES or not hasattr(cluster["model"], "predict"):
            raise ValueError("The saved K-Means model does not match the feature schema.")
        if fingerprint and meta["dataset_sha256"] != fingerprint:
            raise ValueError("The local dataset differs from the dataset used to train the saved models.")
        return bundle
    except FileNotFoundError:
        raise
    except (AttributeError, EOFError, ImportError, InconsistentVersionWarning, KeyError, OSError, TypeError) as exc:
        raise ValueError("The local model artifact is incompatible or unreadable. Retrain the models.") from exc


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
