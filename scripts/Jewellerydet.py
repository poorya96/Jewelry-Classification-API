import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image
import numpy as np
import json

# ------------------------------
# Custom Dataset for Jewelry Images
# ------------------------------
class JewelryDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        self.samples = []
        for target_class in self.classes:
            class_dir = os.path.join(root_dir, target_class)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    path = os.path.join(class_dir, fname)
                    item = (path, self.class_to_idx[target_class])
                    self.samples.append(item)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, target

# ------------------------------
# Model Setup (EfficientNet)
# ------------------------------
def create_model(num_classes):
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    for param in list(model.parameters())[:-10]:
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features=in_features, out_features=num_classes)
    )
    return model

# ------------------------------
# Data Augmentation and Normalization
# ------------------------------
def get_transforms(img_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, test_transform

# ------------------------------
# Save/Load Class Labels
# ------------------------------
def save_class_names(class_names, file_path=os.path.join(os.path.dirname(__file__), 'saved_model', 'jewellery', 'class_names.json')):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(class_names, f)

def load_class_names(file_path=os.path.join(os.path.dirname(__file__), 'saved_model', 'jewellery', 'class_names.json')):
    with open(file_path, 'r') as f:
        class_names = json.load(f)
    return class_names

# ------------------------------
# Training Loop with Validation/Test
# ------------------------------
def _train_model(model, train_loader, val_loader, test_loader, criterion, optimizer, num_epochs, device):
    best_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'test_loss': [], 'test_acc': []}

    for epoch in range(num_epochs):
        # Training
        model.train()
        running_loss = 0.0
        running_corrects = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
        history['train_loss'].append(running_loss / len(train_loader.dataset))
        history['train_acc'].append((running_corrects.double() / len(train_loader.dataset)).item())

        # Validation
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
        history['val_loss'].append(running_loss / len(val_loader.dataset))
        history['val_acc'].append((running_corrects.double() / len(val_loader.dataset)).item())

        # Test
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
        epoch_acc = running_corrects.double() / len(test_loader.dataset)
        history['test_loss'].append(running_loss / len(test_loader.dataset))
        history['test_acc'].append(epoch_acc.item())

        # Save best model
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            os.makedirs(os.path.join(os.path.dirname(__file__), 'saved_model', 'jewellery'), exist_ok=True)
            torch.save(model.state_dict(), os.path.join(os.path.dirname(__file__), 'saved_model', 'jewellery', 'jewelry_model.pth'))

    return model, history

# ------------------------------
# Public Train API Function
# ------------------------------
def train_model_api(train_dir='./dataset/training', test_dir=None, 
                   num_epochs=10, batch_size=16, learning_rate=0.001,
                   img_size=224, validation_split=0.15, test_split=0.15):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_transform, test_transform = get_transforms(img_size)
    full_train_dataset = JewelryDataset(train_dir, transform=train_transform)
    class_names = full_train_dataset.classes
    save_class_names(class_names)
    dataset_size = len(full_train_dataset)
    test_size = int(test_split * dataset_size)
    val_size = int(validation_split * dataset_size)
    train_size = dataset_size - val_size - test_size
    train_dataset, val_dataset, test_dataset = random_split(
        full_train_dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42))
    val_dataset.dataset.transform = test_transform
    test_dataset.dataset.transform = test_transform
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model = create_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model, history = _train_model(model, train_loader, val_loader, test_loader, criterion, optimizer, num_epochs, device)
    os.makedirs(os.path.join(os.path.dirname(__file__), 'saved_model', 'jewellery'), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(os.path.dirname(__file__), 'saved_model', 'jewellery', 'jewelry_model.pth'))
    return model, history, class_names

# ------------------------------
# Predict Image Class with Model
# ------------------------------
def predict_image_api(model_path=None, image_path=None, img_size=224, return_top_k=3):
    class_names = load_class_names()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if model_path is None:
        base_dir = os.path.dirname(__file__)
        model_path = os.path.join(base_dir, 'saved_model', 'jewellery', 'jewelry_model.pth')

    model = create_model(len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        _, preds = torch.max(outputs, 1)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]

    pred_class = class_names[preds.item()]
    pred_prob = probabilities[preds.item()].item()
    top_k_probs, top_k_indices = torch.topk(probabilities, min(return_top_k, len(class_names)))
    top_predictions = [(class_names[idx.item()], prob.item()) for idx, prob in zip(top_k_indices, top_k_probs)]

    return pred_class, pred_prob, top_predictions