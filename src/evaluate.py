import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from datasets import load_dataset, concatenate_datasets
import matplotlib.pyplot as plt
from src.utils import CLASS_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class AnimalsEvalDataset(Dataset):
    def __init__(self, hf_dataset, indices, transform=None):
        self.hf_dataset = hf_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        item = self.hf_dataset[int(self.indices[idx])]
        image = item["image"].convert("RGB")
        label = int(item["label"])
        if self.transform:
            image = self.transform(image)
        return image, label


def load_test_dataset():
    with open("results/dataset_splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    test_indices = splits.get("test") or splits.get("test_indices")
    if test_indices is None:
        raise KeyError("results/dataset_splits.json içinde 'test' anahtarı bulunamadı.")

    ds_dict = load_dataset("rapidata/Animals-10")
    if "train" in ds_dict and "test" in ds_dict:
        full_ds = ds_dict["train"]
        if max(test_indices) >= len(full_ds):
            full_ds = concatenate_datasets([ds_dict["train"], ds_dict["test"]])
    else:
        first_split = list(ds_dict.keys())[0]
        full_ds = ds_dict[first_split]

    return AnimalsEvalDataset(full_ds, test_indices, transform=EVAL_TRANSFORM)


def evaluate():
    print(f"Değerlendirme cihazı: {DEVICE}")
    test_dataset = load_test_dataset()
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    num_classes = len(CLASS_NAMES)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load("models/best_model.pth", map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t, p] += 1

    accuracy = float(np.mean(all_preds == all_labels))
    per_class_metrics = {}
    f1_scores = []

    print("\n--- Test Seti Sınıf Bazlı Sonuçlar ---")
    print(f"{'Sınıf':<14} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Adet':>8}")
    print("-" * 56)

    for i, cls_name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = int(cm[i, :].sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

        per_class_metrics[cls_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }
        print(f"{cls_name:<14} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f} {support:>8}")

    macro_f1 = float(np.mean(f1_scores))
    print("-" * 56)
    print(f"Genel Test Doğruluğu (Accuracy): {accuracy * 100:.2f}%")
    print(f"Macro F1-Score: {macro_f1:.4f}")

    os.makedirs("results", exist_ok=True)
    metrics_output = {
        "test_accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "total_test_samples": len(all_labels),
        "per_class": per_class_metrics,
    }
    with open("results/evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_output, f, indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="Gerçek Sınıf",
        xlabel="Tahmin Edilen Sınıf",
        title=f"Confusion Matrix (Test Accuracy: {accuracy * 100:.2f}%)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("\nSonuçlar 'results/evaluation_metrics.json' ve 'results/confusion_matrix.png' olarak kaydedildi.")


if __name__ == "__main__":
    evaluate()