"""
Embeddings via Ollama (local, free, multilingual) -- Groq has no
embeddings endpoint, so this stays a separate provider from groq_client.py.
"""

import ollama
import numpy as np

def embed_text(text: str) -> np.ndarray:
    """Embed a single string. Ollama's embeddings API takes one prompt at
    a time (unlike some hosted APIs that batch), so callers needing many
    embeddings should loop and call this per item.
    """
    response = ollama.embeddings(model="bge-m3", prompt=text)
    return np.array(response["embedding"], dtype=np.float32)


def recipe_embedding_text(recipe_json: dict) -> str:
    """Build the text that gets embedded for a recipe. Concatenating
    title + summary + ingredient names + tags (not the full steps or raw
    transcript) keeps the embedding focused on what people actually
    search by, rather than diluted by long step-by-step instructions.
    """
    ingredient_names = ", ".join(i["name"] for i in recipe_json["ingredients"])
    tags = ", ".join(recipe_json["tags"])
    return (
        f"{recipe_json['title']}\n"
        f"{recipe_json['summary']}\n"
        f"วัตถุดิบ: {ingredient_names}\n"
        f"แท็ก: {tags}"
    )


def search(
    query_vector: np.ndarray,
    ids: list[int],
    normalized_matrix: np.ndarray,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """Vectorized cosine similarity search.

    normalized_matrix must already be L2-normalized row-wise (that's what
    db.load_embedding_matrix returns). Doing the whole matrix as one dot
    product is what makes this "efficient search" at 500+ recipes --
    it's a single BLAS call, not a Python loop.
    """
    if normalized_matrix.shape[0] == 0:
        return []

    q = query_vector / (np.linalg.norm(query_vector) + 1e-8)
    similarities = normalized_matrix @ q  # shape (N,)

    k = min(top_k, len(ids))
    top_idx = np.argpartition(-similarities, k - 1)[:k]
    top_idx = top_idx[np.argsort(-similarities[top_idx])]  # sort just the top k

    return [(ids[i], float(similarities[i])) for i in top_idx]
