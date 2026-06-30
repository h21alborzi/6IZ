from image_scanner import find_images

def main():
    folder_path = input("Enter the path to your photo folder: \n").strip()

    try:
        images = find_images(folder_path)
        print()
        print(f"Found {len(images)} image(s)")
        print()
        for image_path in images[:20]:
            print(image_path)
        if len(images)>20:
            print()
            print(f"... and {len(images)-20} more image(s)")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
