from pathlib import Path 

IMAGE_EXTENSIONS = {".jpg",".png",".webp",".bmp"}

def find_images(folder_path:str) -> list[Path]:
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder_path}")
    if not folder.is_dir():
        raise NotADirectoryError(f"This is no a folder:{folder_path}")

    image_paths =[]

    for file_path in folder.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(file_path)
    return image_paths
