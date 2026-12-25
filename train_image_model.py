"""Train the X-ray classifier.   python train_image_model.py
The first run downloads PneumoniaMNIST and the pretrained ResNet18 weights."""
import argparse
import json

import numpy as np
import torch
from medmnist import PneumoniaMNIST
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config
from tools.image_model import build_model, to_tensor


class XRays(Dataset):
    def __init__(self, split, size, train=False):
        self.data = PneumoniaMNIST(split=split, download=True, size=size)
        self.size = size
        self.change = transforms.RandomAffine(7, translate=(.05, .05), scale=(.95, 1.05)) if train else None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        image, label = self.data[i]
        if self.change:
            image = self.change(image)
        return to_tensor(image, self.size), int(label[0])


def predict(model, loader, device):
    model.eval()
    labels, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            preds += model(x.to(device)).argmax(dim=1).cpu().tolist()
            labels += y.tolist()
    return labels, preds


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--epochs", type=int, default=5)
    args.add_argument("--size", type=int, default=128, choices=[64, 128, 224])
    args.add_argument("--batch", type=int, default=64)
    args = args.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training on: {device}")

    train, val, test = (XRays(s, args.size, train=s == "train") for s in ("train", "val", "test"))
    train_loader = DataLoader(train, args.batch, shuffle=True)
    val_loader, test_loader = DataLoader(val, args.batch), DataLoader(test, args.batch)

    try:
        model = build_model(pretrained=True)
    except Exception as error:
        print(f"Could not download pretrained weights ({error}). Starting from random weights.")
        model = build_model()
    model.to(device)

    # There are more pneumonia than normal images, so mistakes on normal ones count more.
    counts = np.bincount(train.data.labels.ravel(), minlength=2)
    loss_fn = nn.CrossEntropyLoss(torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        score = f1_score(*predict(model, val_loader, device), average="macro")
        print(f"epoch {epoch}/{args.epochs}  loss {total / len(train):.3f}  validation macro-F1 {score:.3f}")
        if score > best:                     # keep the best epoch, chosen on validation data only
            best = score
            config.WEIGHTS.parent.mkdir(exist_ok=True)
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "size": args.size}, config.WEIGHTS)

    model.load_state_dict(torch.load(config.WEIGHTS, map_location=device, weights_only=True)["model"])
    labels, preds = predict(model, test_loader, device)
    metrics = {"test_images": len(labels), "accuracy": float(np.mean(np.array(labels) == preds)),
               "f1_pneumonia": f1_score(labels, preds), "f1_macro": f1_score(labels, preds, average="macro"),
               "confusion_matrix [[TN, FP], [FN, TP]]": confusion_matrix(labels, preds).tolist()}
    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "image_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nTest results:", json.dumps(metrics, indent=2))
    print(f"Saved the model to {config.WEIGHTS}")


if __name__ == "__main__":
    main()
