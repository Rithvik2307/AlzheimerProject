"""Recover subject identity, which the file names hide.

WHY THIS EXISTS. After removing the pre-augmented duplicates, a ResNet18
reached 99.3% validation balanced accuracy. That was not clinical signal.
1-nearest-neighbour on raw downsampled pixels, with no learning at all,
scored 99.75% on the same split, and 87.6% of validation images had a
training image at correlation > 0.99. The split was being solved by
matching near-identical images, not by detecting dementia.

The cause: the 5,440 originals are not 5,440 independent brains. Clustering
them by pixel correlation at r > 0.985 yields exactly 170 groups of exactly
32 images, and every group is purely one class. Those are 170 SUBJECTS with
32 MRI slices each: 70 Demented, 100 NonDemented. The file names encode it
too, once you read them the right way round: in '26 (44).jpg' the number in
parentheses is the subject and the leading number is the slice index.

A random split over images therefore puts 31 slices of a subject in training
and the 32nd in test. This script recovers the grouping so the split can be
made by subject, which is the only honest way to evaluate.

Run: python3 recover_subjects.py   ->  writes subject_groups.json
"""
import json
import os
import re

import numpy as np
from PIL import Image

AUGMENTED_NAME = re.compile(r'^[0-9a-f]{8}-', re.I)
THRESHOLD = 0.985
SIZE = 48
OUT = "subject_groups.json"


def originals(root="Dataset"):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(f"{root}/{d}"))
    out = []
    for cls in classes:
        for name in sorted(os.listdir(f"{root}/{cls}")):
            if (name.lower().endswith((".jpg", ".jpeg", ".png"))
                    and not AUGMENTED_NAME.match(name)):
                out.append((f"{cls}/{name}", cls))
    return out


def vector(path, s=SIZE):
    a = np.asarray(Image.open(path).convert("L").resize((s, s), Image.BILINEAR),
                   dtype=np.float32).ravel()
    a -= a.mean()
    n = np.linalg.norm(a)
    return a / n if n else a


def components(corr, threshold):
    """Union-find over the pairs above the threshold."""
    n = len(corr)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    rows, cols = np.where(np.triu(corr > threshold, 1))
    for a, b in zip(rows.tolist(), cols.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return [find(i) for i in range(n)]


def main(root="Dataset"):
    items = originals(root)
    print(f"Clustering {len(items)} original images at r > {THRESHOLD}...")
    M = np.stack([vector(f"{root}/{rel}") for rel, _ in items]).astype(np.float32)
    corr = M @ M.T
    np.fill_diagonal(corr, -1.0)

    roots = components(corr, THRESHOLD)
    uniq = {r: i for i, r in enumerate(sorted(set(roots)))}
    groups = [uniq[r] for r in roots]

    sizes = {}
    purity = {}
    for (rel, cls), g in zip(items, groups):
        sizes[g] = sizes.get(g, 0) + 1
        purity.setdefault(g, set()).add(cls)

    mixed = [g for g, c in purity.items() if len(c) > 1]
    print(f"  {len(sizes)} groups, sizes {sorted(set(sizes.values()))}")
    print(f"  groups spanning more than one class: {len(mixed)}")
    for cls in sorted({c for _, c in items}):
        n = sum(1 for g, c in purity.items() if c == {cls})
        print(f"  {cls}: {n} subjects")

    mapping = {rel: g for (rel, _), g in zip(items, groups)}
    with open(OUT, "w") as f:
        json.dump({"threshold": THRESHOLD, "size": SIZE, "groups": mapping}, f)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
