from pathlib import Path
from PIL import Image
from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "clip-ViT-B-32"

class ImageEmbedder:
    def __init__(self):
        print("Loading CLIP model...")
        self.model = SentenceTransformer(MODEL_NAME)
        print("CLIP model loaded.")

    def embed_image(self, image_path: Path) -> np.ndarray | None:

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")

                embedding = self.model.encode(
                    img,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )

                return embedding.astype("float32")

        except Exception as error:
            print(f"Could not embed image: {image_path}")
            print(f"Reason: {error}")
            return Non

    def embed_text(self, text:str) -> np.ndarray:
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            )
        return embedding.astype("float32")
