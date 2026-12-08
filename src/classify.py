import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from src.utils import CLASS_NAMES

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = None

_EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def _get_model():
    global _MODEL
    if _MODEL is None:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        model.load_state_dict(torch.load("models/best_model.pth", map_location=_DEVICE, weights_only=True))
        model = model.to(_DEVICE)
        model.eval()
        _MODEL = model
    return _MODEL

def classify_image(image_path: str) -> tuple[str, float]:
    """Görsel yolunu alır; (tahmin_edilen_sınıf, güven_skoru) döndürür."""
    model = _get_model()
    image = Image.open(image_path).convert("RGB")
    tensor = _EVAL_TRANSFORM(image).unsqueeze(0).to(_DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        confidence, pred_idx = torch.max(probs, dim=0)

    return CLASS_NAMES[int(pred_idx)], float(confidence)