import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
from scripts.Jewellerydet import create_model, get_transforms

# ------------------------------------------
# تنظیمات و مدل را یکبار بارگذاری کن (singleton)
# ------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = None
_transform = None

def load_model(model_path="scripts/saved_model/jewellery/jewelry_model.pth", num_classes=10):
    global _model
    if _model is None:
        _model = create_model(num_classes)
        _model.load_state_dict(torch.load(model_path, map_location=device))
        _model.to(device)
        _model.eval()
    return _model

def get_test_transform():
    global _transform
    if _transform is None:
        _, _transform = get_transforms()
    return _transform

# ------------------------------------------
# تابع استخراج ویژگی از تصویر
# ------------------------------------------

def extract_deep_features(image_path):
    model = load_model()
    transform = get_test_transform()

    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model.features(image_tensor)
        pooled = F.adaptive_avg_pool2d(features, (1, 1)).view(features.size(0), -1)

    return pooled.squeeze(0).cpu().numpy()
