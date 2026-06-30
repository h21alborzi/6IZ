from pathlib import Path 
from PIL import Image, UnidetifiedImageError

def validate_image(image_path: Path) -> bool:
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except (UnidetifiedImageError,OSError,ValueError):
        return False
def get_image_info(image_path: Path) -> dict | None:
    try: with Image.open(image_path) as img:
        return {"path":str(image_path),"format":img.format,"width":img.width, "height":img.height, "mode":img.mode,}
    except (UnidetifiedImageError,OSError,ValueError):
        return None
