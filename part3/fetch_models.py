"""One-time setup: vendor the sentence-embedding model into models/embedder/.

This is the only script in the repository that requires network access. Run it once
after cloning if models/embedder/ is missing; everything else -- training, evaluation,
the agent, the transcripts -- then runs fully offline.

    python part3/fetch_models.py
"""
import pathlib
import shutil
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from part3.local_models import EMBEDDING_MODEL_DIR, EMBEDDING_MODEL_NAME

# Files SentenceTransformer needs at load time. Anything else in the snapshot (ONNX
# exports, TensorFlow/OpenVINO weights, extra tokenizer formats) is dead weight in git.
_KEEP_SUFFIXES = {".json", ".txt", ".safetensors"}
_DROP_NAMES = {"pytorch_model.bin", "tf_model.h5", "model.ckpt.index", "rust_model.ot"}


def _prune(path: pathlib.Path) -> None:
    """Drop duplicate weight formats so the committed snapshot stays small."""
    for item in sorted(path.rglob("*")):
        if item.is_dir():
            continue
        if item.name in _DROP_NAMES or item.suffix not in _KEEP_SUFFIXES:
            item.unlink()
    for item in sorted(path.rglob("*"), reverse=True):
        if item.is_dir() and not any(item.iterdir()):
            item.rmdir()


def main() -> None:
    from sentence_transformers import SentenceTransformer

    if EMBEDDING_MODEL_DIR.exists():
        print(f"{EMBEDDING_MODEL_DIR} already exists -- removing and re-fetching")
        shutil.rmtree(EMBEDDING_MODEL_DIR)

    print(f"downloading {EMBEDDING_MODEL_NAME} (requires network) ...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    EMBEDDING_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(EMBEDDING_MODEL_DIR))
    _prune(EMBEDDING_MODEL_DIR)

    total = sum(f.stat().st_size for f in EMBEDDING_MODEL_DIR.rglob("*") if f.is_file())
    print(f"saved local snapshot to {EMBEDDING_MODEL_DIR} ({total / 1e6:.1f} MB)")
    print("Part 3 will now load the embedding model offline.")


if __name__ == "__main__":
    main()
