"""Training.

WHAT CHANGED, and why each one mattered.

- Pretrained ResNet18 instead of a from-scratch CNN. The old model was
  UNDERFITTING: training loss stalled at 0.590 against a majority-class
  baseline of 0.677, so it had barely pulled away from guessing on data it
  could see.
- A validation split chooses the epoch. The old script saved whatever the
  last epoch produced and called it 'best_model.pth'.
- Class-weighted loss. 2,240 Demented against 3,200 NonDemented, weighted
  equally before, which pushed predictions toward the majority class.
- A learning-rate schedule and early stopping, instead of 10 fixed epochs
  at one rate.
- Model selection on BALANCED accuracy, not plain accuracy, which an
  imbalanced set makes misleading.

The test set is not touched here at all. That is evaluate.py's job, once.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_data_loaders, class_counts
from model import build_model, ARCHITECTURES

ARCH = "resnet18"
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 7          # epochs without improvement before stopping
CHECKPOINT = "best_model.pth"


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_split(model, loader, device, num_classes):
    """Returns (accuracy, balanced_accuracy) on a loader."""
    model.eval()
    correct = total = 0
    per_class_right = [0] * num_classes
    per_class_total = [0] * num_classes
    with torch.no_grad():
        for images, labels in loader:
            preds = model(images.to(device)).argmax(1).cpu()
            correct += (preds == labels).sum().item()
            total += labels.numel()
            for p, y in zip(preds.tolist(), labels.tolist()):
                per_class_total[y] += 1
                per_class_right[y] += int(p == y)
    recalls = [r / t for r, t in zip(per_class_right, per_class_total) if t]
    return correct / total, sum(recalls) / len(recalls)


def train():
    device = pick_device()
    print(f"Training on: {device}  |  architecture: {ARCH}")

    spec = ARCHITECTURES[ARCH]
    train_loader, val_loader, _ = get_data_loaders(
        batch_size=BATCH_SIZE, channels=spec["channels"],
        img_size=spec["img_size"])

    classes, counts = class_counts()
    # Inverse-frequency weights, normalised to mean 1.
    total = sum(counts)
    weights = torch.tensor([total / (len(counts) * c) for c in counts],
                           dtype=torch.float32, device=device)
    print(f"Training counts {dict(zip(classes, counts))}  "
          f"class weights {[round(w, 3) for w in weights.tolist()]}")

    model = build_model(ARCH, num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_bacc, best_epoch, since_best = 0.0, 0, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
        scheduler.step()

        acc, bacc = evaluate_split(model, val_loader, device, len(classes))
        flag = ""
        if bacc > best_bacc:
            best_bacc, best_epoch, since_best = bacc, epoch, 0
            torch.save({"state_dict": model.state_dict(), "arch": ARCH,
                        "classes": classes, "val_balanced_accuracy": bacc},
                       CHECKPOINT)
            flag = "  <- best, saved"
        else:
            since_best += 1

        print(f"Epoch [{epoch:2d}/{EPOCHS}]  loss {running/len(train_loader):.4f}"
              f"  val acc {acc*100:5.2f}%  val balanced {bacc*100:5.2f}%{flag}")

        if since_best >= PATIENCE:
            print(f"No validation improvement for {PATIENCE} epochs. Stopping.")
            break

    print(f"\nBest epoch {best_epoch}, validation balanced accuracy "
          f"{best_bacc*100:.2f}%. Saved to {CHECKPOINT}.")
    print("Now run evaluate.py. That is the only time the test set is used.")


if __name__ == "__main__":
    train()
