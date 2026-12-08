import json
import platform
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

from src.utils import set_seed, CLASS_NAMES

class AnimalsSubset(Dataset):
    def __init__(self, hf_dataset, indices, transform=None):
        self.hf_dataset = hf_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = int(self.indices[idx])
        item = self.hf_dataset[real_idx]
        image = item["image"].convert("RGB")
        label = item["label"]
        if self.transform:
            image = self.transform(image)
        return image, label

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device} | Python: {platform.python_version()} | PyTorch: {torch.__version__}")

    # 1. Veri setini yükle ve etiket isimlerini kontrol et
    ds = load_dataset("Rapidata/Animals-10", split="train")
    hf_label_names = ds.features["label"].names
    print("Veri seti sınıfları:", hf_label_names)

    labels = ds["label"]
    all_indices = list(range(len(ds)))

    # 2. İki aşamalı stratifiye bölme (%70 Train, %15 Val, %15 Test)
    train_idx, temp_idx, _, temp_labels = train_test_split(
        all_indices, labels, test_size=0.30, stratify=labels, random_state=42
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=temp_labels, random_state=42
    )

    # Bölme bilgisini kaydet (evaluate.py buradan okuyacak)
    split_info = {
        "seed": 42,
        "total_samples": len(ds),
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        "label_names": hf_label_names
    }
    with open("results/dataset_splits.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f)

    # 3. Transform tanımları (Augmentation sadece Train için)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_loader = DataLoader(AnimalsSubset(ds, train_idx, train_transform), batch_size=32, shuffle=True)
    val_loader = DataLoader(AnimalsSubset(ds, val_idx, eval_transform), batch_size=32, shuffle=False)

    # 4. Pretrained ResNet18 modelini 10 sınıfa uyarla
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    epochs = 10

    best_val_acc = 0.0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_train_loss = running_loss / len(train_idx)
        train_losses.append(epoch_train_loss)

        # Validation aşaması
        model.eval()
        val_loss, correct = 0.0, 0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = model(images)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()

        epoch_val_loss = val_loss / len(val_idx)
        epoch_val_acc = correct / len(val_idx)
        val_losses.append(epoch_val_loss)

        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), "models/best_model.pth")
            print("  -> Yeni en iyi model kaydedildi!")

    # 5. Eğitim eğrilerini çiz ve kaydet
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), train_losses, label="Train Loss")
    plt.plot(range(1, epochs + 1), val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/training_curves.png")
    print("Eğitim tamamlandı!")

if __name__ == "__main__":
    main()