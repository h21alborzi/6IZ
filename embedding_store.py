from pathlib import Path
import json
import numpy as np


DATA_DIR = Path("data")
EMBEDDINGS_FILE = DATA_DIR / "image_embeddings.npy"
METADATA_FILE = DATA_DIR / "image_metadata.json"


def normalize_path(path: str | Path) -> str:
    """
    Convert a path into a consistent absolute path string.
    This helps us compare paths correctly.
    """

    return str(Path(path).expanduser().resolve())


def index_exists() -> bool:
    """
    Check if saved index files already exist.
    """

    return EMBEDDINGS_FILE.exists() and METADATA_FILE.exists()


def save_index(metadata: list[dict], embeddings: np.ndarray) -> None:
    """
    Save metadata and embeddings to disk.
    """

    DATA_DIR.mkdir(exist_ok=True)

    if len(metadata) != len(embeddings):
        raise ValueError("Metadata and embeddings length do not match.")

    embeddings = embeddings.astype("float32")

    np.save(EMBEDDINGS_FILE, embeddings)

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print(f"Saved embeddings to: {EMBEDDINGS_FILE}")
    print(f"Saved metadata to: {METADATA_FILE}")


def save_embeddings(image_paths: list[Path], embeddings: list[np.ndarray]) -> None:
    """
    Save image paths and their embeddings to disk.
    This is useful when creating a new index from zero.
    """

    metadata = []

    for image_path in image_paths:
        metadata.append({
            "path": normalize_path(image_path)
        })

    embeddings_array = np.vstack(embeddings).astype("float32")

    save_index(metadata, embeddings_array)


def load_embeddings() -> tuple[list[dict], np.ndarray]:
    """
    Load saved image paths and embeddings from disk.
    """

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(f"Missing file: {EMBEDDINGS_FILE}. >>TRY BUILDING INDEX! (OPTION 1)<<")

    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"Missing file: {METADATA_FILE}. >>TRY BUILDING INDEX! (OPTION 1)<<")

    embeddings = np.load(EMBEDDINGS_FILE).astype("float32")

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return metadata, embeddings


def load_index_or_empty() -> tuple[list[dict], np.ndarray | None]:
    """
    Load the current index if it exists.
    If it does not exist, return an empty index.
    """

    if not index_exists():
        return [], None

    return load_embeddings()
