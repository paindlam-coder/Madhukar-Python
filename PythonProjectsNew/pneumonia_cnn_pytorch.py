"""Educational chest X-ray image classifier. NOT for clinical use."""
import argparse
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASSES = ("NORMAL", "PNEUMONIA")
SIZE = 64


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_demo(root, count=16):
    """Create artificial patterns ONLY to test the software pipeline."""
    root = Path(root)
    rng = np.random.default_rng(42)
    for split in ("train", "val", "test"):
        for label in CLASSES:
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(count if split == "train" else max(4, count // 4)):
                a = rng.normal(65, 10, (SIZE, SIZE)).clip(0, 255).astype(np.uint8)
                image = Image.fromarray(a, mode="L")
                draw = ImageDraw.Draw(image)
                draw.ellipse((10, 8, 53, 58), outline=135, width=2)
                if label == "PNEUMONIA":
                    draw.ellipse((22, 23, 42, 43), fill=205)
                image.save(folder / f"{label.lower()}_{index:03}.png")
    print(f"Synthetic demo dataset saved in {root}; NOT real X-rays.")


class XrayDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        for class_index, class_name in enumerate(CLASSES):
            folder = Path(root) / class_name
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing class directory: {folder}")
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    self.samples.append((path, class_index))
        if not self.samples:
            raise ValueError(f"No images found under {root}")
        if len({label for _, label in self.samples}) != len(CLASSES):
            raise ValueError(f"Both NORMAL and PNEUMONIA images are required in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as im:
            image = im.convert("L").resize((SIZE, SIZE))
            pixels = np.asarray(image, dtype=np.float32).copy() / 255.0
            tensor = torch.from_numpy(pixels).unsqueeze(0)
        return tensor, torch.tensor(label, dtype=torch.long)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 16 * 16, 32), nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, device):
    model.eval()
    confusion = np.zeros((2, 2), dtype=np.int64)
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1).cpu().numpy()
            for actual, predicted in zip(labels.numpy(), predictions):
                confusion[actual, predicted] += 1
    tn, fp = confusion[0, 0], confusion[0, 1]
    fn, tp = confusion[1, 0], confusion[1, 1]
    safe = lambda a, b: float(a / b) if b else 0.0
    metrics = {
        "accuracy": safe(tp + tn, confusion.sum()),
        "precision": safe(tp, tp + fp),
        "recall_sensitivity": safe(tp, tp + fn),
        "specificity": safe(tn, tn + fp),
        "f1": safe(2 * tp, 2 * tp + fp + fn),
    }
    return confusion, metrics


def train(args):
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = XrayDataset(Path(args.data) / "train")
    val_data = XrayDataset(Path(args.data) / "val")
    test_data = XrayDataset(Path(args.data) / "test")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    test_loader = DataLoader(test_data, batch_size=args.batch_size)
    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best_score = -1.0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
        _, val_metrics = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{args.epochs} | loss={running_loss/len(train_data):.4f} | val_accuracy={val_metrics['accuracy']:.3f}")
        if val_metrics["accuracy"] > best_score:
            best_score = val_metrics["accuracy"]
            torch.save(model.state_dict(), args.model)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    confusion, metrics = evaluate(model, test_loader, device)
    print("Test confusion matrix [rows=actual, columns=predicted]:\n", confusion)
    for name, value in metrics.items():
        print(f"Test {name}: {value:.3f}")
    print("Saved best validation model:", args.model)


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()
    with Image.open(args.image) as im:
        pixels = np.asarray(im.convert("L").resize((SIZE, SIZE)), dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        index = int(np.argmax(probabilities))
        print(f"Predicted class: {CLASSES[index]}; model score: {probabilities[index]:.3f}")
    print("Model score is NOT a calibrated medical probability or diagnosis.")


def main():
    parser = argparse.ArgumentParser(description="Educational PyTorch CNN X-ray classification")
    parser.add_argument("mode", choices=["demo", "train", "predict"])
    parser.add_argument("--data", default="xray_data")
    parser.add_argument("--model", default="pneumonia_cnn.pt")
    parser.add_argument("--image", default="")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.mode == "demo":
        make_demo(args.data)
        train(args)
    elif args.mode == "train":
        train(args)
    else:
        if not args.image:
            parser.error("predict requires --image PATH")
        predict(args)


if __name__ == "__main__":
    main()
