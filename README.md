# Animal Explorer — Image Classification & RAG Agent

**Animal Explorer**, hayvan görsellerini ince ayar yapılmış bir **ResNet18** modeliyle sınıflandıran, tahmin edilen türe ait bilgileri yerel bir **ChromaDB** bilgi tabanından getiren (RAG) ve tüm karar sürecini **LangGraph** durum grafiğiyle yöneten bir ajan sistemidir. Çalıştırmalar isteğe bağlı olarak **LangSmith** ile izlenebilir.

Raporlar bir dil modeliyle üretilmez: getirilen pasajlar sabit bir Markdown şablonuna yerleştirilir.

## Özellikler

- 10 hayvan sınıfı: *Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel*
- Her sınıf için 6 kategoride (*Identification, Habitat, Diet, Behavior, Life cycle, Ecological role*) toplam 60 kaynak etiketli bilgi pasajı
- Düşük güvenli tahminlerde bilgi getirmeyi atlayan güven eşiği
- Kanıt bulunamadığında bunu açıkça belirten rapor yolu
- Eğitilmiş model ağırlıkları ve hazır vektör veritabanı repoya dahildir

## Mimari

| Katman | Teknoloji | Görev |
|---|---|---|
| Sınıflandırma | PyTorch ResNet18 | Tahmin edilen sınıf ve güven skoru |
| Bilgi tabanı (RAG) | ChromaDB + `sentence-transformers/all-MiniLM-L6-v2` | Tahmin edilen türe ait pasajları kosinüs mesafesiyle getirme |
| Orkestrasyon | LangGraph | Durum yönetimi ve koşullu yönlendirme |
| Gözlemlenebilirlik | LangSmith | Düğüm geçişlerinin ve sürelerin izlenmesi |

### LangGraph durum grafiği

```mermaid
flowchart TD
    A[classify_image] --> B[check_prediction]
    B -- "güven < 0.70" --> E[generate_report]
    B -- "güven >= 0.70" --> C[retrieve_information]
    C --> D[check_evidence]
    D -- "kanıt yeterli / yetersiz" --> E
    E --> F[finish]
```

`generate_report` düğümü duruma göre üç rapor türünden birini üretir:

| `status` | Koşul | Rapor |
|---|---|---|
| `success` | Güven yeterli ve kanıt bulundu | Pasajlar, kayıt kimlikleri, mesafeler ve kaynaklar |
| `low_confidence` | Güven skoru eşiğin altında | Belirsizlik uyarısı, bilgi getirilmez |
| `no_evidence` | Pasaj yok veya en yakın mesafe > 1.25 | Eksik kanıt uyarısı |

Grafiğin durumu (`AgentState`) [src/agent.py](src/agent.py) içinde tanımlıdır.

## Klasör Yapısı

```text
Animal_Explorer/
├── chroma_db/                  # Kalıcı ChromaDB vektör veritabanı
├── knowledge_base/             # 60 kayıtlık JSONL bilgi tabanı (referans)
├── models/
│   └── best_model.pth          # Eğitilmiş ResNet18 ağırlıkları (~45 MB)
├── results/
│   ├── sample_reports/         # Örnek Markdown raporları
│   ├── confusion_matrix.png
│   ├── dataset_splits.json     # Train / val / test indeksleri
│   ├── end_to_end_eval_30.json # 30 görsellik uçtan uca test sonuçları
│   ├── evaluation_metrics.json # Test seti metrikleri
│   ├── langgraph_workflow.mmd
│   ├── langgraph_workflow.png
│   └── training_curves.png
├── src/
│   ├── agent.py                # LangGraph durumu, düğümler, yönlendirmeler
│   ├── build_vector_db.py      # Vektör veritabanını oluşturur
│   ├── classify.py             # ResNet18 çıkarımı
│   ├── evaluate.py             # Test seti değerlendirmesi
│   ├── retrieve.py             # ChromaDB anlamsal arama
│   ├── train.py                # ResNet18 eğitimi
│   └── utils.py                # Sınıf adları ve seed ayarı
├── .env.example                # Ortam değişkeni şablonu
├── LICENSE                     # MIT lisansı
├── main.py                     # Senaryolar ve uçtan uca test
└── requirements.txt
```

> Vektör veritabanı, [src/build_vector_db.py](src/build_vector_db.py) içindeki `KNOWLEDGE_BASE` sözlüğünden oluşturulur. `knowledge_base/` altındaki JSONL dosyası ayrı bir metin sürümüdür ve mevcut akış tarafından okunmaz.

## Kurulum

Python 3.10 veya üzeri gereklidir.

```bash
git clone https://github.com/cavitcankey/Animal_Explorer.git
cd Animal_Explorer
python -m venv venv
```

Sanal ortamı etkinleştirin:

```bash
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate
```

Bağımlılıkları yükleyin:

```bash
pip install -r requirements.txt
```

### LangSmith izleme (isteğe bağlı)

`.env.example` dosyasını `.env` adıyla kopyalayıp doldurun:

```env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=<langsmith_api_anahtarınız>
LANGCHAIN_PROJECT=animal-explorer
```

`.env` dosyası `.gitignore` içindedir ve repoya eklenmemelidir.

## Kullanım

Tüm komutlar proje kök dizininden çalıştırılır.

```bash
# Uçtan uca senaryolar ve 30 görsellik test
python main.py

# Vektör veritabanını yeniden oluşturma
python -m src.build_vector_db

# LangGraph diyagramını dışa aktarma
python -m src.agent

# Test seti değerlendirmesi
python -m src.evaluate

# Modeli yeniden eğitme (models/best_model.pth üzerine yazar)
python -m src.train
```

Veri seti ([Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10)) ve gömme modeli ilk çalıştırmada Hugging Face üzerinden indirilir.

`main.py` üç senaryoyu çalıştırır:

1. **Başarılı:** Güvenli tahmin ve pasajlara dayalı rapor
2. **Düşük güven:** Eşik yapay olarak `0.999999` yapılarak belirsizlik yolu sınanır
3. **Eksik kanıt:** Spider kayıtları çıkarılmış bir koleksiyonla sorgu yapılır

## Eğitim

- ImageNet ön eğitimli ResNet18, son katman 10 sınıfa uyarlanmış
- 23.554 görsel, stratifiye bölme: 16.487 eğitim / 3.533 doğrulama / 3.534 test (seed 42)
- AdamW (`lr=3e-4`), batch 32, 10 epoch
- Veri artırma: rastgele kırpma, yatay çevirme, parlaklık ve kontrast değişimi

![Eğitim ve doğrulama kayıp eğrileri](results/training_curves.png)

## Test Metrikleri

### Sınıflandırma (3.534 test görseli)

| Metrik | Değer |
|---|---|
| Accuracy | **%94.77** |
| Macro F1 | **0.9408** |

| Sınıf | Precision | Recall | F1 | Adet |
|---|---|---|---|---|
| Butterfly | 0.9701 | 0.9419 | 0.9558 | 241 |
| Cat | 0.9337 | 0.9389 | 0.9363 | 180 |
| Chicken | 0.9680 | 0.9443 | 0.9560 | 449 |
| Cow | 0.9245 | 0.9074 | 0.9159 | 270 |
| Dog | 0.9624 | 0.9211 | 0.9413 | 722 |
| Elephant | 0.9662 | 0.9226 | 0.9439 | 155 |
| Horse | 0.9667 | 0.9667 | 0.9667 | 390 |
| Sheep | 0.7927 | 0.9466 | 0.8628 | 206 |
| Spider | 0.9629 | 0.9969 | 0.9796 | 651 |
| Squirrel | 0.9551 | 0.9444 | 0.9497 | 270 |

![Karmaşıklık matrisi](results/confusion_matrix.png)

### Uçtan uca (30 görsel, sınıf başına 3)

| Metrik | Değer |
|---|---|
| Doğru sınıflandırma | **28 / 30 (%93.33)** |
| `success` / `low_confidence` | 28 / 2 |
| Ortalama süre (modeller yüklendikten sonra) | ~0.034 sn / görsel |

## Bilinen Sınırlamalar

- Güven eşiği her hatayı yakalamaz. Testte `Dog_3` (%64.20, `Chicken`) engellenmiş, ancak `Horse_1` %72.77 güvenle `Sheep` olarak tahmin edilip eşiği geçmiştir.
- Eşik doğru tahminleri de eleyebilir (`Cat_3`, %51.38).
- Arama, tahmin edilen etikete göre filtrelendiği için kanıt kontrolü yanlış sınıflandırmayı tespit edemez.
- Model yalnızca 10 sınıfı tanır; bunların dışındaki görseller de bu sınıflardan birine atanır.

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
