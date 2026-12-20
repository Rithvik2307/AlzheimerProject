"""Final evaluation on the held-out test split.

Run this ONCE, when the model is finished. Every time you look at the test
score and then change something, the test set loses a little of its meaning.
Use validation for all tuning: train.py reports it every epoch.
"""
import torch
from sklearn.metrics import (confusion_matrix, classification_report,
                             balanced_accuracy_score)
from dataset import get_data_loaders
from model import build_model, ARCHITECTURES

CHECKPOINT = "best_model.pth"

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

try:
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
except FileNotFoundError:
    raise SystemExit(f"'{CHECKPOINT}' not found. Run train.py first.")

arch = ckpt.get("arch", "cnn")
class_names = ckpt.get("classes", ["Demented", "NonDemented"])
spec = ARCHITECTURES[arch]
print(f"Checkpoint: {arch}, validation balanced accuracy "
      f"{ckpt.get('val_balanced_accuracy', float('nan'))*100:.2f}%")
print("Class index order:", dict(enumerate(class_names)))

_, _, test_loader = get_data_loaders(channels=spec["channels"],
                                     img_size=spec["img_size"])

model = build_model(arch, num_classes=len(class_names)).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()

preds, labels = [], []
with torch.no_grad():
    for images, y in test_loader:
        preds.extend(model(images.to(device)).argmax(1).cpu().tolist())
        labels.extend(y.tolist())

print("\n--- Classification report (TEST set) ---")
print(classification_report(labels, preds, target_names=class_names, digits=4))

cm = confusion_matrix(labels, preds)
print("--- Confusion matrix (rows = true, columns = predicted) ---")
print("          " + "".join(f"{c:>14}" for c in class_names))
for name, row in zip(class_names, cm):
    print(f"{name:>10}" + "".join(f"{v:>14}" for v in row))

acc = cm.diagonal().sum() / cm.sum()
majority = max(cm.sum(axis=1)) / cm.sum()
bacc = balanced_accuracy_score(labels, preds)

dem = class_names.index("Demented") if "Demented" in class_names else 0
tp = int(cm[dem][dem]); fn = int(cm[dem].sum() - tp)

print(f"\nAccuracy               {acc*100:6.2f}%")
print(f"Majority-class baseline{majority*100:6.2f}%   (predict the larger class always)")
print(f"Balanced accuracy      {bacc*100:6.2f}%   (50% would be a coin flip)")
print(f"Lift over baseline     {(acc-majority)*100:+6.2f} points")
print(f"\nCaught Demented cases (true positives):  {tp}")
print(f"Missed Demented cases (false negatives): {fn}")
