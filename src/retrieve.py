import chromadb
from chromadb.utils import embedding_functions

_CLIENT = None
_EMB_FN = None

def _get_collection(collection_name: str = "animal_knowledge"):
    global _CLIENT, _EMB_FN
    if _CLIENT is None:
        _CLIENT = chromadb.PersistentClient(path="./chroma_db")
    if _EMB_FN is None:
        _EMB_FN = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _CLIENT.get_collection(name=collection_name, embedding_function=_EMB_FN)

def retrieve_information(
    predicted_label: str,
    top_k: int = 6,
    collection_name: str = "animal_knowledge"
) -> list[dict]:
    """Tahmin edilen hayvan etiketine göre ChromaDB'den top-k pasaj döndürür."""
    collection = _get_collection(collection_name)
    query_text = (
        f"{predicted_label} identification physical characteristics "
        f"habitat diet behavior life cycle ecological role"
    )

    results = collection.query(
        query_texts=[query_text],
        n_results=top_k,
        where={"animal_label": predicted_label}
    )

    retrieved = []
    if results and results["ids"] and len(results["ids"][0]) > 0:
        for i in range(len(results["ids"][0])):
            retrieved.append({
                "record_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": float(results["distances"][0][i])
            })
    return retrieved

if __name__ == "__main__":
    # top-k=3 ve top-k=6 karşılaştırması
    for k in [3, 6]:
        docs = retrieve_information("Elephant", top_k=k)
        print(f"\n=== Elephant için top_k={k} Sonuçları ({len(docs)} kayıt) ===")
        for d in docs:
            print(f"  [{d['record_id']}] Konu: {d['metadata']['topic']} | Distance: {d['distance']:.4f}")