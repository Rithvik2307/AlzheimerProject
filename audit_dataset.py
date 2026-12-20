"""Evidence for the leakage claim in the README. Run: python3 audit_dataset.py

Compares pre-augmented images against the originals they were generated
from, with a control group so the numbers mean something. Two different
brain MRIs already correlate highly, so a high correlation on its own
proves nothing. The control is what makes the comparison valid.
"""
import os
import re
import random
import numpy as np
from PIL import Image

AUG = re.compile(r'^[0-9a-f]{8}-', re.I)
SIZE = 64
SEED = 2


def load(path, s=SIZE):
    a = np.asarray(Image.open(path).convert("L").resize((s, s), Image.BILINEAR),
                   dtype=np.float32).ravel()
    a -= a.mean()
    n = np.linalg.norm(a)
    return a / n if n else a


def audit(cls, data_dir="Dataset", n_ref=1200, n_sample=500, n_control=400):
    rng = random.Random(SEED)
    names = os.listdir(f"{data_dir}/{cls}")
    augmented = [n for n in names if AUG.match(n)]
    originals = [n for n in names if not AUG.match(n)]

    ref = rng.sample(originals, min(n_ref, len(originals)))
    M_ref = np.stack([load(f"{data_dir}/{cls}/{n}") for n in ref])

    sample = rng.sample(augmented, min(n_sample, len(augmented)))
    best_aug = (np.stack([load(f"{data_dir}/{cls}/{n}") for n in sample])
                @ M_ref.T).max(axis=1)

    rest = [n for n in originals if n not in set(ref)]
    control = rng.sample(rest, min(n_control, len(rest)))
    best_ctl = (np.stack([load(f"{data_dir}/{cls}/{n}") for n in control])
                @ M_ref.T).max(axis=1)

    print(f"\n{cls}: {len(augmented)} augmented, {len(originals)} originals")
    print(f"{'threshold':>10} {'augmented':>12} {'control':>12}")
    for thr in (0.9999, 0.999, 0.995):
        print(f"{thr:>10} {(best_aug > thr).mean() * 100:>11.1f}%"
              f" {(best_ctl > thr).mean() * 100:>11.1f}%")


if __name__ == "__main__":
    for cls in ("Demented", "NonDemented"):
        audit(cls)
    print("\nAn augmented image matching an original at r > 0.999 while no "
          "control original does is a duplicate, not a coincidence.")
