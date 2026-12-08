import os
import json
import time
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from datasets import load_dataset
from src.agent import app, export_workflow_diagram
from src.utils import set_seed, CLASS_NAMES

load_dotenv()


def prepare_missing_evidence_collection():
    """Senaryo C için Spider kayıtları çıkarılmış test koleksiyonunu hazırlar."""
    client = chromadb.PersistentClient(path="./chroma_db")
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    source_col = client.get_collection(name="animal_knowledge", embedding_function=emb_fn)
    all_data = source_col.get(include=["documents", "metadatas", "embeddings"])

    try:
        client.delete_collection(name="animal_knowledge_missing_test")
    except Exception:
        pass

    missing_col = client.create_collection(
        name="animal_knowledge_missing_test",
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}
    )

    ids, docs, metas, embs = [], [], [], []
    for i, meta in enumerate(all_data["metadatas"]):
        if meta.get("animal_label") != "Spider":
            ids.append(all_data["ids"][i])
            docs.append(all_data["documents"][i])
            metas.append(meta)
            embs.append(all_data["embeddings"][i])

    missing_col.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)


def run_single_image(image_path: str, threshold: float = 0.70, collection: str = "animal_knowledge"):
    initial_state = {
        "image_path": image_path,
        "collection_name": collection,
        "confidence_threshold": threshold,
        "top_k": 6,
        "predicted_class": "",
        "confidence": 0.0,
        "is_confident": False,
        "retrieved_docs": [],
        "has_sufficient_evidence": False,
        "report": "",
        "status": "",
        "warnings": []
    }
    start = time.perf_counter()
    result = app.invoke(initial_state)
    elapsed = time.perf_counter() - start
    return result, elapsed


def main():
    set_seed(42)
    os.makedirs("results/sample_reports", exist_ok=True)
    os.makedirs("results/temp_test_images", exist_ok=True)

    # 1. LangGraph diyagramını ve Senaryo C koleksiyonunu hazırla
    export_workflow_diagram()
    prepare_missing_evidence_collection()

    # Test seti indekslerini yükle
    with open("results/dataset_splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)
    test_indices = splits.get("test_indices") or splits.get("test")
    ds = load_dataset("Rapidata/Animals-10", split="train")

    # Her 10 sınıftan 3'er test görseli (toplam 30 görsel) diske geçici kaydet
    class_samples = {i: [] for i in range(len(CLASS_NAMES))}
    for idx in test_indices:
        lbl = ds[int(idx)]["label"]
        if len(class_samples[lbl]) < 3:
            img_path = f"results/temp_test_images/{CLASS_NAMES[lbl]}_{len(class_samples[lbl])+1}.jpg"
            ds[int(idx)]["image"].convert("RGB").save(img_path)
            class_samples[lbl].append((img_path, CLASS_NAMES[lbl]))
        if all(len(v) == 3 for v in class_samples.values()):
            break

    # 2. Üç LangSmith senaryosunu çalıştır
    print("\n--- LANGSMITH SENARYOLARI ÇALIŞTIRILIYOR ---")

    # Senaryo A: Başarılı sınıflandırma ve bilgi getirme
    res_ok, _ = run_single_image(class_samples[5][0][0], threshold=0.70, collection="animal_knowledge")
    with open("results/sample_reports/report_1_success_elephant.md", "w", encoding="utf-8") as f:
        f.write(res_ok["report"])
    print("1) Başarılı senaryo tamamlandı -> status:", res_ok["status"])

    # Senaryo B: Düşük güven skorlu (belirsiz) sınıflandırma testi
    res_uncertain, _ = run_single_image(class_samples[1][0][0], threshold=0.999999, collection="animal_knowledge")
    with open("results/sample_reports/report_2_uncertain_cat.md", "w", encoding="utf-8") as f:
        f.write(res_uncertain["report"])
    print("2) Belirsiz güven senaryosu tamamlandı -> status:", res_uncertain["status"])

    # Senaryo C: Eksik kanıt senaryosu (Spider kayıtları silinmiş koleksiyonla)
    res_missing, _ = run_single_image(class_samples[8][0][0], threshold=0.70, collection="animal_knowledge_missing_test")
    with open("results/sample_reports/report_3_missing_evidence_spider.md", "w", encoding="utf-8") as f:
        f.write(res_missing["report"])
    print("3) Eksik kanıt senaryosu tamamlandı -> status:", res_missing["status"])

    # 3. 30 Test Görseli ile Uçtan Uca Değerlendirme ve Ek Örnek Raporlar
    print("\n--- 30 TEST GÖRSELİ UÇTAN UCA DEĞERLENDİRME ---")
    eval_logs = []
    correct_count = 0
    total_time = 0.0
    extra_saved = 0

    for lbl_idx, samples in class_samples.items():
        for img_path, true_label in samples:
            res, elapsed = run_single_image(img_path, threshold=0.70, collection="animal_knowledge")
            is_correct = (res["predicted_class"] == true_label)
            if is_correct:
                correct_count += 1
            total_time += elapsed

            eval_logs.append({
                "image": img_path,
                "true_label": true_label,
                "predicted_label": res["predicted_class"],
                "confidence": round(res["confidence"], 4),
                "correct": is_correct,
                "status": res["status"],
                "retrieved_count": len(res["retrieved_docs"]),
                "execution_time_sec": round(elapsed, 4)
            })

            # Ek örnek raporlar kaydet
            if extra_saved < 4 and res["status"] == "success":
                extra_saved += 1
                fname = f"results/sample_reports/report_{3+extra_saved}_{true_label.lower()}.md"
                with open(fname, "w", encoding="utf-8") as f:
                    f.write(res["report"])

    with open("results/end_to_end_eval_30.json", "w", encoding="utf-8") as f:
        json.dump(eval_logs, f, indent=2)

    print(f"Toplam 30 görselde doğru sınıflandırma: {correct_count}/30 ({correct_count/30:.2%})")
    print(f"Ortalama uçtan uca çalışma süresi: {total_time/30:.4f} sn")
    print("Tüm örnek raporlar results/sample_reports/ klasörüne kaydedildi.")


if __name__ == "__main__":
    main()