"""Beginner PyTorch traffic sign classifier. Demo data are synthetic, not road-ready."""
import argparse
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASSES = ('Stop', 'SpeedLimit', 'Yield')
SIZE = 64


def seed_everything(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


def image_to_tensor(image):
    pixels = torch.tensor(list(image.getdata()), dtype=torch.float32)
    return pixels.reshape(SIZE, SIZE, 3).permute(2, 0, 1).div_(255.0)


def make_demo(root, count=18):
    """Create small synthetic examples for a smoke test, not real validation."""
    root = Path(root)
    rng = random.Random(42)
    for split in ('train', 'val', 'test'):
        for label in CLASSES:
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count if split == 'train' else max(6, count // 3)):
                image = Image.new('RGB', (SIZE, SIZE), (215, 225, 230))
                draw = ImageDraw.Draw(image)
                shift = rng.randint(-3, 3)
                if label == 'Stop':
                    draw.polygon([(18+shift, 8), (45+shift, 8), (57+shift, 20),
                                  (57+shift, 43), (45+shift, 55), (18+shift, 55)],
                                 fill='red')
                elif label == 'SpeedLimit':
                    draw.ellipse((9+shift, 9, 55+shift, 55), fill='white',
                                 outline='red', width=6)
                    draw.text((22+shift, 25), '30', fill='black')
                else:
                    draw.polygon([(8+shift, 12), (56+shift, 12), (32+shift, 55)],
                                 fill='white', outline='red', width=6)
                image.save(folder / f'{label.lower()}_{i:03d}.png')
    print(f'Synthetic demonstration dataset created: {root}')


class SignDataset(Dataset):
    def __init__(self, folder):
        self.items = []
        folder = Path(folder)
        for index, label in enumerate(CLASSES):
            subdir = folder / label
            if not subdir.is_dir():
                raise FileNotFoundError(f'Missing class folder: {subdir}')
            for path in sorted(subdir.iterdir()):
                if path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
                    self.items.append((path, index))
        if not self.items:
            raise ValueError(f'No images found in {folder}')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            image = image.convert('RGB').resize((SIZE, SIZE))
            return image_to_tensor(image), label


class TrafficCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, len(CLASSES))

    def forward(self, x):
        x = self.features(x)
        return self.classifier(torch.flatten(x, 1))


def evaluate(model, loader, device):
    model.eval()
    confusion = [[0] * len(CLASSES) for _ in CLASSES]
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu().tolist()
            for actual, predicted in zip(labels.tolist(), predictions):
                confusion[actual][predicted] += 1
    total = sum(sum(row) for row in confusion)
    accuracy = sum(confusion[i][i] for i in range(len(CLASSES))) / max(total, 1)
    print('Confusion matrix (rows=true, columns=predicted):')
    print(confusion)
    print(f'Accuracy: {accuracy:.3f}')
    for index, label in enumerate(CLASSES):
        tp = confusion[index][index]
        precision = tp / max(sum(row[index] for row in confusion), 1)
        recall = tp / max(sum(confusion[index]), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        print(f'{label}: precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}')
    return accuracy


def train(root, epochs, model_path, batch_size=12):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    training = DataLoader(SignDataset(Path(root) / 'train'),
                          batch_size=batch_size, shuffle=True)
    validation = DataLoader(SignDataset(Path(root) / 'val'),
                            batch_size=batch_size)
    model = TrafficCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in training:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
        print(f'Epoch {epoch + 1}/{epochs} loss={running_loss / len(training.dataset):.4f}')
        score = evaluate(model, validation, device)
        if score > best_accuracy:
            best_accuracy = score
            torch.save(model.state_dict(), model_path)
            print(f'Saved best checkpoint: {model_path}')


def load_model(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrafficCNN().to(device)
    try:
        weights = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        weights = torch.load(model_path, map_location=device)
    model.load_state_dict(weights)
    model.eval()
    return model, device


def predict(model_path, image_path):
    model, device = load_model(model_path)
    with Image.open(image_path) as image:
        image = image.convert('RGB').resize((SIZE, SIZE))
        tensor = image_to_tensor(image).unsqueeze(0).to(device)
        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1)[0].cpu()
        for name, probability in zip(CLASSES, probabilities):
            print(f'{name}: {probability.item():.1%}')
        print(f'Predicted class: {CLASSES[probabilities.argmax().item()]}')


def main():
    parser = argparse.ArgumentParser(description='PyTorch traffic sign CNN tutorial')
    parser.add_argument('mode', choices=['demo', 'train', 'evaluate', 'predict'])
    parser.add_argument('--data', default='traffic_sign_data')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--model', default='traffic_sign_cnn.pt')
    parser.add_argument('--image', default=None)
    args = parser.parse_args()
    seed_everything()
    if args.mode == 'demo':
        make_demo(args.data)
        train(args.data, args.epochs, args.model, args.batch_size)
        model, device = load_model(args.model)
        evaluate(model, DataLoader(SignDataset(Path(args.data) / 'test'),
                                   batch_size=args.batch_size), device)
    elif args.mode == 'train':
        train(args.data, args.epochs, args.model, args.batch_size)
    elif args.mode == 'evaluate':
        model, device = load_model(args.model)
        evaluate(model, DataLoader(SignDataset(Path(args.data) / 'test'),
                                   batch_size=args.batch_size), device)
    else:
        if not args.image:
            parser.error('--image is required for predict mode')
        predict(args.model, args.image)


if __name__ == '__main__':
    main()
