from pathlib import Path
from PIL import Image, UnidentifiedImageError


def validate_image(image_path: Path) -> bool:

    try:
        with Image.open(image_path) as img:
            img.verify()
        return True

    except (UnidentifiedImageError, OSError, ValueError):
        return False


def get_image_info(image_path: Path) -> dict | None:

    try:
        with Image.open(image_path) as img:
            return {
                "format": img.format,
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
            }

    except (UnidentifiedImageError, OSError, ValueError):
        return None
