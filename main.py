from embedding_store import *
from view import create_results_page
from image_scanner import find_images
from image_loader import validate_image, get_image_info
from image_embedder import ImageEmbedder
from search_engine import search_by_text, search_by_image

import numpy as np
from pathlib import Path
from datetime import datetime

TEST_LIMIT = None

LOGS_DIR = Path("logs")
FAILED_IMAGES_LOG = LOGS_DIR / "failed_images.txt"


def log_failed_image(image_path: Path, reason: str) -> None:

    LOGS_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now().isoformat(timespec="seconds")

    with open(FAILED_IMAGES_LOG, "a", encoding="utf-8") as file:
        file.write(f"[{timestamp}] {image_path} | {reason}\n")


def print_progress(current: int, total: int, image_path: Path) -> None:

    percent = (current / total) * 100

    print(f"[{current}/{total}] {percent:.1f}% - {image_path}")

def create_image_metadata(image_path: Path) -> dict | None:

    image_info = get_image_info(image_path)

    if image_info is None:
        return None

    resolved_path = Path(image_path).expanduser().resolve()

    return {
        "path": normalize_path(resolved_path),
        "filename": resolved_path.name,
        "folder": str(resolved_path.parent),
        "extension": resolved_path.suffix.lower(),
        "width": image_info["width"],
        "height": image_info["height"],
        "mode": image_info["mode"],
        "format": image_info["format"],
        "file_size": resolved_path.stat().st_size,
        "date_indexed": datetime.now().isoformat(timespec="seconds"),
    }

def clean_missing_images():

    try:
        metadata, embeddings = load_embeddings()
    except FileNotFoundError as error:
        print(f"Error: {error}")
        print("No index found. Build the index first.")
        return

    if len(metadata) != len(embeddings):
        print("Error: metadata and embeddings length do not match.")
        return

    kept_metadata = []
    kept_embeddings = []
    removed_metadata = []

    for item, embedding in zip(metadata, embeddings):
        image_path = Path(item["path"])

        if image_path.exists() and image_path.is_file():
            kept_metadata.append(item)
            kept_embeddings.append(embedding)
        else:
            removed_metadata.append(item)

    print()
    print(f"Original indexed images: {len(metadata)}")
    print(f"Existing images kept: {len(kept_metadata)}")
    print(f"Missing images removed: {len(removed_metadata)}")

    if not removed_metadata:
        print()
        print("No missing images found. Index is already clean.")
        return

    if not kept_embeddings:
        print()
        print("All indexed images are missing.")
        confirm = input("Delete the entire index? Type YES to confirm: ").strip()

        if confirm != "YES":
            print("Cleanup cancelled.")
            return

        save_index([], np.empty((0, embeddings.shape[1]), dtype="float32"))
        print("Index cleaned. No images remain.")
        return

    cleaned_embeddings = np.vstack(kept_embeddings).astype("float32")

    save_index(kept_metadata, cleaned_embeddings)

    print()
    print("Index cleanup complete.")

    print()
    print("Removed images:")
    print("-" * 40)

    for item in removed_metadata[:20]:
        print(item["path"])

    if len(removed_metadata) > 20:
        print(f"... and {len(removed_metadata) - 20} more.")

def build_index(folder_path: str):
    old_metadata, old_embeddings = load_index_or_empty()

    if old_embeddings is None:
        print()
        print("No existing index found. A new index will be created.")
        existing_paths = set()
    else:
        print()
        print(f"Loaded existing index with {len(old_metadata)} image(s).")
        existing_paths = {item["path"] for item in old_metadata}

    image_paths = find_images(folder_path)

    print()
    print(f"Found {len(image_paths)} possible image file(s).")
    print("Checking valid images and skipping already-indexed images...")
    print()

    new_valid_images = []
    invalid_count = 0
    skipped_count = 0

    for image_path in image_paths:
        normalized = normalize_path(image_path)

        if normalized in existing_paths:
            skipped_count += 1
            continue

        if validate_image(image_path):
            new_valid_images.append(image_path)
        else:
            invalid_count += 1
            log_failed_image(image_path, "Invalid or broken image")

    print(f"Already indexed images skipped: {skipped_count}")
    print(f"Invalid/broken images skipped: {invalid_count}")
    print(f"New valid images to index: {len(new_valid_images)}")

    if not new_valid_images:
        print()
        print("No new images to index.")
        return

    new_valid_images = new_valid_images[:TEST_LIMIT]

    print()
    print("This may take some time for large folders.")
    print(f"Generating embeddings for {len(new_valid_images)} new image(s)...")
    print()

    embedder = ImageEmbedder()

    new_metadata = []
    new_embeddings = []

    total = len(new_valid_images)

    for index, image_path in enumerate(new_valid_images, start=1):
        print_progress(index, total, image_path)

        try:
            embedding = embedder.embed_image(image_path)

            if embedding is None:
                log_failed_image(image_path, "Embedding returned None")
                continue

            metadata_record = create_image_metadata(image_path)

            if metadata_record is None:
                log_failed_image(image_path, "Could not create metadata")
                continue

            new_metadata.append(metadata_record)
            new_embeddings.append(embedding)

        except KeyboardInterrupt:
            print()
            print("Indexing stopped by user.")
            print("Saving progress so far...")

            break

        except Exception as error:
            log_failed_image(image_path, str(error))
            continue

    if not new_embeddings:
        print()
        print("No new embeddings were created.")
        return

    new_embeddings_array = np.vstack(new_embeddings).astype("float32")

    if old_embeddings is None:
        final_metadata = new_metadata
        final_embeddings = new_embeddings_array
    else:
        final_metadata = old_metadata + new_metadata
        final_embeddings = np.vstack([
            old_embeddings,
            new_embeddings_array,
        ]).astype("float32")

    save_index(final_metadata, final_embeddings)

    print()
    print("Index update complete.")
    print(f"New images indexed: {len(new_metadata)}")
    print(f"Total indexed images: {len(final_metadata)}")
    if FAILED_IMAGES_LOG.exists():
        print(f"Failed image log: {FAILED_IMAGES_LOG}")

def test_load_index():
    metadata, embeddings = load_embeddings()

    print()
    print("Loaded saved index.")
    print(f"Number of images: {len(metadata)}")
    print(f"Embedding array shape: {embeddings.shape}")

    print()
    print("First saved image:")
    print(metadata[0]["path"])


def text_search():
    metadata, image_embeddings = load_embeddings()

    print()
    print("Loaded saved image index.")
    print(f"Number of images: {len(metadata)}")

    query = input("Enter search text: ").strip()

    if not query:
        print("Search query cannot be empty.")
        return

    top_k_input = input("How many results do you want? Default is 5: ").strip()

    if top_k_input:
        top_k = int(top_k_input)
    else:
        top_k = 5

    embedder = ImageEmbedder()

    query_embedding = embedder.embed_text(query)

    results = search_by_text(
        query_embedding=query_embedding,
        image_embeddings=image_embeddings,
        metadata=metadata,
        top_k=top_k,
    )

    print()
    print(f"Top results for: {query}")
    print("-" * 40)

    for result in results:
        print(f"Score: {result['score']:.4f}")
        print(f"Image: {result['path']}")
        print("-" * 40)

    create_results_page(query, results)

def image_search():
    metadata, image_embeddings = load_embeddings()

    print()
    print("Loaded saved image index.")
    print(f"Number of images: {len(metadata)}")

    sample_image_path = input("Enter the path to your sample image: ").strip()

    if not sample_image_path:
        print("Sample image path cannot be empty.")
        return

    sample_image = Path(sample_image_path)

    if not sample_image.exists():
        print(f"Sample image does not exist: {sample_image}")
        return

    if not sample_image.is_file():
        print(f"This is not a file: {sample_image}")
        return

    if not validate_image(sample_image):
        print("This image is invalid or unsupported.")
        return

    top_k_input = input("How many results do you want? Default is 5: ").strip()

    if top_k_input:
        top_k = int(top_k_input)
    else:
        top_k = 5

    embedder = ImageEmbedder()

    query_image_embedding = embedder.embed_image(sample_image)

    if query_image_embedding is None:
        print("Could not create embedding for the sample image.")
        return

    results = search_by_image(
        query_image_embedding=query_image_embedding,
        image_embeddings=image_embeddings,
        metadata=metadata,
        top_k=top_k,
    )

    print()
    print(f"Top results for sample image: {sample_image}")
    print("-" * 40)

    for result in results:
        print(f"Score: {result['score']:.4f}")
        print(f"Image: {result['path']}")
        print("-" * 40)

    create_results_page(
        query=f"Sample image: {sample_image}",
        results=results,
    )
def main():
    print("Smart Photo Search")
    print()
    print("1. Build image index")
    print("2. Load saved index")
    print("3. Search by text")
    print("4. Search by image")
    print("5. Clean missing images")
    print("0. Quit")
    print()

    choice = input("Choose an option: ").strip()

    while choice != "0":

        if choice == "1":
            folder_path = input("Enter the path to your photo folder: ").strip()
            build_index(folder_path)

        elif choice == "2":
            test_load_index()

        elif choice == "3":
            text_search()

        elif choice =="4":
            image_search()

        elif choice =="5":
            clean_missing_images()

        else:
            print("Invalid choice.")
        print()
        print("1. Build image index")
        print("2. Load saved index")
        print("3. Search by text")
        print("4. Search by image")
        print("5. Clean missing images")
        print("0. Quit")
        print()
        choice = input().strip()

if __name__ == "__main__":
    main()
