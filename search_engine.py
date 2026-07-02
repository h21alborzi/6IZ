import numpy as np


def search_by_text(
    query_embedding: np.ndarray,
    image_embeddings: np.ndarray,
    metadata: list[dict],
    top_k: int = 5,
) -> list[dict]:

    if len(metadata) != len(image_embeddings):
        raise ValueError("Metadata and embeddings length do not match.")

    scores = image_embeddings @ query_embedding

    best_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in best_indices:
        results.append({
            "path": metadata[index]["path"],
            "score": float(scores[index]),
        })

    return results

def search_by_image(
    query_image_embedding: np.ndarray,
    image_embeddings: np.ndarray,
    metadata: list[dict],
    top_k: int = 5,
) -> list[dict]:


    if len(metadata) != len(image_embeddings):
        raise ValueError("Metadata and embeddings length do not match.")

    scores = image_embeddings @ query_image_embedding

    best_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in best_indices:
        results.append({
            "path": metadata[index]["path"],
            "score": float(scores[index]),
        })

    return results
