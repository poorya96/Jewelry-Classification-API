import os
import sys
import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
from torch.autograd import Variable

# ------------------------- Set Safe Path to Model ------------------------- #
BASE_DIR = os.path.dirname(__file__)
U2NET_DIR = os.path.join(BASE_DIR, 'saved_model', 'remove-bg', 'U-2-Net')
MODEL_PATH = os.path.join(U2NET_DIR, 'u2net.pth')

sys.path.append(U2NET_DIR)

# ------------------------- Import U2NET Model ------------------------- #
from model import U2NET

# ------------------------- Load U2NET Model ------------------------- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = U2NET(3, 1)
net.load_state_dict(torch.load(MODEL_PATH, map_location=device))
net.to(device)
net.eval()

# ------------------------- Define Input Transform ------------------------- #
transform = transforms.Compose([
    transforms.Resize((320, 320)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ------------------------- Background Removal Function ------------------------- #
def remove_background(input_path, output_path, margin=0):
    """
    Removes background from an image using U2NET and saves the full image with transparency (no cropping).

    Args:
        input_path (str): Path to input image
        output_path (str): Path to save the output image (PNG with alpha channel)

    Returns:
        str: Path to the output image
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    image = Image.open(input_path).convert('RGB')
    orig_size = image.size

    input_tensor = transform(image).unsqueeze(0).to(device)
    input_tensor = Variable(input_tensor)

    with torch.no_grad():
        d1, *_ = net(input_tensor)
        pred = d1[:, 0, :, :]

        # Normalize prediction to range [0, 1]
        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
        mask = pred.squeeze().cpu().numpy()

    # Resize mask to original image size
    mask = cv2.resize(mask, orig_size)
    mask = (mask * 255).astype(np.uint8)
    mask[mask < 15] = 35  # minimum alpha to keep edges slightly visible
    # Create RGBA image (no cropping, full size)
    image_np = np.array(image)
    alpha = np.expand_dims(mask, axis=2)
    rgba = np.concatenate((image_np, alpha), axis=2)

    Image.fromarray(rgba).save(output_path)
    return output_path
