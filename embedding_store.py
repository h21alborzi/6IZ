from pathlib import Path
import json
import numpy as np


DATA_DIR = Path("data")
EMBEDDINGS_FILE = DATA_DIR / "image_embeddings.npy"
METADATA_FILE = DATA_DIR / "image_metadata.json"


def save_embeddings(image_paths: list[Path], embeddings: list[np.ndarray]) -> None:

    DATA_DIR.mkdir(exist_ok=True)

    metadata = []

    for image_path in image_paths:
        metadata.append({
            "path": str(image_path)
        })

    embeddings_array = np.vstack(embeddings).astype("float32")

    np.save(EMBEDDINGS_FILE, embeddings_array)

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print(f"Saved embeddings to: {EMBEDDINGS_FILE}")
    print(f"Saved metadata to: {METADATA_FILE}")


def load_embeddings() -> tuple[list[dict], np.ndarray]:

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(f"Missing file: {EMBEDDINGS_FILE}")

    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"Missing file: {METADATA_FILE}")

    embeddings = np.load(EMBEDDINGS_FILE)

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return metadata, embeddings
