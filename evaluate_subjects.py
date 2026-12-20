"""Subject-level evaluation. The correct unit of analysis.

The test set is 800 images, but they are 32 slices from each of 25 patients.
Slices from one patient are highly correlated, so a percentage quoted over
800 images implies a precision the data does not support. The patient is the
independent sample, and the patient is also what a clinician diagnoses.

This script pools each patient's 32 slices into one prediction, two ways:
  - majority vote over the per-slice predictions
  - mean predicted probability across the slices
and reports Wilson confidence intervals, which stay honest at n = 25.
"""
import json
import math
import os

import torch
from dataset import get_data_loaders, SPLIT_FILE, SUBJECT_FILE
from model import build_model, ARCHITECTURES
from torchvision import datasets

CHECKPOINT = "best_model.pth"


def wilson(k, n, z=1.96):
    """Confidence interval for a proportion that behaves at small n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def main():
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "cnn")
    class_names = ckpt.get("classes", ["Demented", "NonDemented"])
    spec = ARCHITECTURES[arch]

    model = build_model(arch, num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # The loaders shuffle nothing for test, so order matches the split list.
    _, _, test_loader = get_data_loaders(channels=spec["channels"],
                                         img_size=spec["img_size"])
    test_idx = torch.load(SPLIT_FILE)["test"]
    subjects = json.load(open(SUBJECT_FILE))["groups"]
    samples = datasets.ImageFolder(root="./Dataset").samples

    probs, labels = [], []
    with torch.no_grad():
        for images, y in test_loader:
            p = torch.softmax(model(images.to(device)), dim=1)[:, 0].cpu()
            probs.extend(p.tolist())
            labels.extend(y.tolist())

    per_subject = {}
    for idx, prob, y in zip(test_idx, probs, labels):
        path = samples[idx][0]
        key = subjects["/".join(path.split(os.sep)[-2:])]
        d = per_subject.setdefault(key, {"probs": [], "label": y})
        d["probs"].append(prob)

    print(f"\nTest set: {len(labels)} slices from {len(per_subject)} patients\n")

    for how in ("majority vote", "mean probability"):
        right = 0
        by_class = {}
        for d in per_subject.values():
            ps = d["probs"]
            score = (sum(p > 0.5 for p in ps) / len(ps) if how == "majority vote"
                     else sum(ps) / len(ps))
            pred = 0 if score > 0.5 else 1
            ok = int(pred == d["label"])
            right += ok
            c = by_class.setdefault(d["label"], [0, 0])
            c[0] += ok
            c[1] += 1
        n = len(per_subject)
        lo, hi = wilson(right, n)
        recalls = [c[0] / c[1] for c in by_class.values()]
        print(f"{how}:")
        print(f"   patients correct      {right}/{n}  = {right/n*100:.1f}%")
        print(f"   95% confidence interval  {lo*100:.1f}% to {hi*100:.1f}%")
        print(f"   balanced accuracy     {sum(recalls)/len(recalls)*100:.1f}%")
        for lab, c in sorted(by_class.items()):
            print(f"     {class_names[lab]:<12} {c[0]}/{c[1]} correct")
        print()

    maj = max(sum(1 for d in per_subject.values() if d["label"] == k)
              for k in (0, 1)) / len(per_subject)
    print(f"Majority-class baseline at patient level: {maj*100:.1f}%")
    print("\nWith 25 patients the interval is wide. That is the honest "
          "precision of this dataset, not a flaw in the evaluation.")


if __name__ == "__main__":
    main()
