"""Beginner PyTorch CNN digit classifier. Demo needs no internet; MNIST mode needs torchvision and download."""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

SIZE = 28


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def image_to_tensor(image):
    image = image.convert('L').resize((SIZE, SIZE))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels.copy()).unsqueeze(0)


class SyntheticDigits(Dataset):
    """Rendered digits for pipeline testing, NOT a substitute for MNIST."""
    def __init__(self, samples=1200, seed=42):
        self.samples = samples
        self.seed = seed
        font_file = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
        self.font = ImageFont.truetype(font_file, 22) if Path(font_file).exists() else ImageFont.load_default()

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        rng = random.Random(self.seed + index)
        label = index % 10
        image = Image.new('L', (SIZE, SIZE), color=0)
        draw = ImageDraw.Draw(image)
        bounds = draw.textbbox((0, 0), str(label), font=self.font)
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        x = (SIZE - width) // 2 - bounds[0] + rng.randint(-2, 2)
        y = (SIZE - height) // 2 - bounds[1] + rng.randint(-2, 2)
        draw.text((x, y), str(label), fill=rng.randint(185, 255), font=self.font)
        return image_to_tensor(image), label


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def load_data(source, batch_size, limit):
    if source == 'demo':
        dataset = SyntheticDigits(samples=1200)
        train_set, test_set = random_split(dataset, [960, 240], generator=torch.Generator().manual_seed(42))
    else:
        try:
            from torchvision import datasets, transforms
        except (ImportError, RuntimeError) as exc:
            raise SystemExit('MNIST mode needs compatible torch and torchvision: pip install torch torchvision') from exc
        transform = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor()])
        train_set = datasets.MNIST('data', train=True, download=True, transform=transform)
        test_set = datasets.MNIST('data', train=False, download=True, transform=transform)
        if limit:
            train_set = torch.utils.data.Subset(train_set, range(min(limit, len(train_set))))
            test_set = torch.utils.data.Subset(test_set, range(min(max(100, limit // 5), len(test_set))))
    return DataLoader(train_set, batch_size=batch_size, shuffle=True), DataLoader(test_set, batch_size=batch_size)


def evaluate(model, loader, device):
    model.eval()
    matrix = torch.zeros(10, 10, dtype=torch.int64)
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            for truth, prediction in zip(labels, predictions):
                matrix[int(truth), int(prediction)] += 1
    accuracy = matrix.diag().sum().item() / max(1, matrix.sum().item())
    precision = matrix.diag().float() / matrix.sum(dim=0).clamp(min=1)
    recall = matrix.diag().float() / matrix.sum(dim=1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-9)
    print(f'Accuracy: {accuracy:.3f} | Macro precision: {precision.mean():.3f} | Macro recall: {recall.mean():.3f} | Macro F1: {f1.mean():.3f}')
    print('Confusion matrix (rows=true, columns=predicted):\n', matrix.numpy())


def train(args):
    seed_everything()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, test_loader = load_data(args.source, args.batch_size, args.limit)
    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_function = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        print(f'Epoch {epoch + 1}/{args.epochs}: loss={total_loss / len(train_loader.dataset):.4f}')
        evaluate(model, test_loader, device)
        torch.save({'weights': model.cpu().state_dict(), 'source': args.source}, args.model)
        print(f'Saved model: {args.model}')
        if args.source == 'demo':
            image, label = SyntheticDigits()[7]
            output = Image.fromarray((image.squeeze(0).numpy() * 255).astype(np.uint8))
            output.save('example_digit.png')
            print(f'Created example_digit.png (digit {label})')


def predict(args):
    if not Path(args.image).is_file():
        raise SystemExit(f'Image not found: {args.image}')
    if not Path(args.model).is_file():
        raise SystemExit(f'Model not found: {args.model}. Train first.')
    model = DigitCNN()
    try:
        checkpoint = torch.load(args.model, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(args.model, map_location='cpu')
    model.load_state_dict(checkpoint['weights'])
    model.eval()
    with Image.open(args.image) as image, torch.no_grad():
        probabilities = torch.softmax(model(image_to_tensor(image).unsqueeze(0)), dim=1)[0]
        print(f'Predicted digit: {int(probabilities.argmax())} | Confidence: {float(probabilities.max()):.1%}')
    print('Note: confidence is not a guarantee of correctness.')


def main():
    parser = argparse.ArgumentParser(description='PyTorch CNN handwritten digit recognition')
    parser.add_argument('command', choices=['train', 'predict'])
    parser.add_argument('--source', choices=['demo', 'mnist'], default='demo')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--limit', type=int, default=0, help='Optional MNIST training sample cap')
    parser.add_argument('--model', default='digit_cnn.pt')
    parser.add_argument('--image', default='example_digit.png')
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
    else:
        predict(args)


if __name__ == '__main__':
    main()
