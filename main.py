from image_scanner import find_images
from image_loader import validate_image, get_image_info
from image_embedder import ImageEmbedder

def main():
    folder_path = input("Enter the path to your photo folder: \n").strip()

    try:
        image_paths = find_images(folder_path)
        print()
        print(f"Found {len(image_paths)} possible image file(s).")
        print()
        valid_images=[]
        invalid_images=[]
        for image_path in image_paths:
            if validate_image(image_path):
                valid_images.append(image_path)
            else:
                invalid_images.append(image_path)

        print(f"Valid images:{len(valid_images)}")
        print(f"Invalid images:{len(invalid_images)} \n")
        print("First 10 valid images:")
        print("*" *40)
        for image_path in valid_images[:10]:
            info = get_image_info(image_path)
            if info is not None:
                print(f"Path: {info['path']}")
                print(f"Format: {info['format']}")
                print(f"Size: {info['width']} x {info['height']}")
                print(f"Mode: {info['mode']}")
                print("-" * 40)
        if invalid_images:
            print("\n some invalid images where skipped.")
            for image_path in invalid_images[:10]:
                print("X ",image_path)


        embedder = ImageEmbedder()

        print()
        print("Generating embeddings for first 5 images...")
        print()

        for image_path in valid_images[:5]:
            embedding = embedder.embed_image(image_path)

            if embedding is not None:
                print(f"Image: {image_path}")
                print(f"Embedding shape: {embedding.shape}")
                print(f"First 5 numbers: {embedding[:5]}")
                print("-" * 40)

    except Exception as e:
        print(f"Error {e}")
if __name__ == "__main__":
    main()
