"""Resolves the sentence-embedding model to a copy vendored inside this repository,
so Part 3 runs with zero network calls.

MOCK_LLM mode is the default and graded mode, and the brief requires it to work with no
API keys and no network access. `SentenceTransformer("all-MiniLM-L6-v2")` does not meet
that bar: it resolves the name through the HuggingFace Hub, which downloads ~90 MB on a
cold cache and still issues revision HEAD requests on a warm one (visibly stalling for
30-60s of retry backoff when the machine is offline).

`models/embedder/` holds a full local snapshot of the model, committed to the repo. This
module points SentenceTransformer at that directory and sets the Hub offline flags before
huggingface_hub is imported, so no request is ever attempted.

Run `python part3/fetch_models.py` once to create the snapshot (the only step in this
repository that needs network access).
"""
import os
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EMBEDDING_MODEL_DIR = REPO_ROOT / "models" / "embedder"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Marker files that indicate a usable local snapshot rather than an empty directory.
_REQUIRED_FILES = ("config.json", "modules.json")


def _snapshot_is_present(path: pathlib.Path) -> bool:
    return path.is_dir() and all((path / name).exists() for name in _REQUIRED_FILES)


def enable_offline_mode() -> None:
    """Tell huggingface_hub/transformers never to touch the network.

    Must run before those libraries are imported, which is why part3/rag.py imports this
    module first. Any value already set by the user is left alone.
    """
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(var, "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def get_embedding_model_path() -> pathlib.Path | str:
    """Local snapshot directory if it exists, otherwise the plain Hub model name.

    The fallback keeps a fresh checkout working (it will download once, online) instead of
    hard-failing, but the committed snapshot is what makes the offline guarantee real.
    """
    if _snapshot_is_present(EMBEDDING_MODEL_DIR):
        enable_offline_mode()
        return EMBEDDING_MODEL_DIR
    return EMBEDDING_MODEL_NAME
