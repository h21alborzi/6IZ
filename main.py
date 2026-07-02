from image_scanner import find_images
from image_loader import validate_image
from image_embedder import ImageEmbedder
from embedding_store import save_embeddings, load_embeddings
from search_engine import search_by_text, search_by_image
from view import create_results_page

from pathlib import Path

TEST_LIMIT = 20


def build_index(folder_path: str):
    image_paths = find_images(folder_path)

    print()
    print(f"Found {len(image_paths)} possible image file(s).")
    print("Checking valid images...")
    print()

    valid_images = []

    for image_path in image_paths:
        if validate_image(image_path):
            valid_images.append(image_path)

    print(f"Valid images: {len(valid_images)}")

    if not valid_images:
        print("No valid images found.")
        return

    valid_images = valid_images[:TEST_LIMIT]

    print()
    print(f"Generating embeddings for {len(valid_images)} image(s)...")
    print()

    embedder = ImageEmbedder()

    saved_image_paths = []
    embeddings = []

    for index, image_path in enumerate(valid_images, start=1):
        print(f"[{index}/{len(valid_images)}] Embedding: {image_path}")

        embedding = embedder.embed_image(image_path)

        if embedding is not None:
            saved_image_paths.append(image_path)
            embeddings.append(embedding)

    if not embeddings:
        print("No embeddings were created.")
        return

    save_embeddings(saved_image_paths, embeddings)

    print()
    print("Index build complete.")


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
    print("0. Quit")
    print()

    choice = input("Choose an option: ").strip()

    if choice == "1":
        folder_path = input("Enter the path to your photo folder: ").strip()
        build_index(folder_path)

    elif choice == "2":
        test_load_index()

    elif choice == "3":
        text_search()
    elif choice =="4":
        image_search()

    elif choice == "0":
        return 0
    else:
        print("Invalid choice.")


if __name__ == "__main__":
    main()
