"""Data loading, corrected.

TWO BUGS WERE FIXED HERE.

1. The split was not held out. The old get_data_loaders called random_split
   with no seed, and train.py and evaluate.py each called it separately, so
   every call drew a different split. Most images evaluate.py scored on had
   already been trained on.

2. The dataset is pre-augmented, and that is the worse problem. Of the
   24,000 files, 18,560 have UUID names and are augmented copies generated
   from the 5,440 originals. Measured at 64x64 with mean-centred pixel
   correlation, 16.2% of augmented images match an original at r > 0.999,
   against 0.0% for a control group of held-out originals. Those copies land
   on both sides of any image-level split, so the model sees test images in
   training no matter how the split is seeded. See audit_dataset.py.

THE FIX: train on the ORIGINAL images only, and augment on the fly during
training instead, where it cannot reach evaluation.

THREE-WAY SPLIT. 70% train, 15% validation, 15% test. The validation set
picks the epoch and the hyperparameters. The test set is looked at once, at
the very end. Without this separation, tuning against the test score
re-contaminates it just as surely as the leak did.

THE SPLIT IS BY SUBJECT. An earlier version split at image level and a
ResNet18 reached 99.3% validation balanced accuracy, which was not real.
1-nearest-neighbour on raw pixels scored 99.75% on that same split with no
learning at all. The cause: the 5,440 originals are 170 subjects with 32
slices each, so a random split put 31 slices of a subject in training and
the rest in test. recover_subjects.py recovers that grouping, and every
image of a subject now goes to exactly one split.
"""
import json
import os
import re
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

SPLIT_FILE = "split_indices_v3.pt"
SUBJECT_FILE = "subject_groups.json"
SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
AUGMENTED_NAME = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-'
                            r'[0-9a-f]{4}-[0-9a-f]{12}\.(jpg|jpeg|png)$', re.I)

# ImageNet statistics, because the model starts from ImageNet weights.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _transforms(channels, img_size, train):
    """Augmentation lives here, in the TRAIN branch only."""
    steps = [transforms.Grayscale(num_output_channels=channels),
             transforms.Resize((img_size, img_size))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=8, translate=(0.05, 0.05),
                                    scale=(0.95, 1.05)),
        ]
    steps.append(transforms.ToTensor())
    if channels == 3:
        steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)


def _original_indices(samples):
    """Indices of images that are NOT pre-augmented copies."""
    return [i for i, (path, _) in enumerate(samples)
            if not AUGMENTED_NAME.match(os.path.basename(path))]


def _load_or_make_split(samples):
    if os.path.exists(SPLIT_FILE):
        s = torch.load(SPLIT_FILE)
        print(f"Reusing the saved split in {SPLIT_FILE}.")
        return s["train"], s["val"], s["test"]

    if not os.path.exists(SUBJECT_FILE):
        raise FileNotFoundError(
            f"{SUBJECT_FILE} not found. Run: python3 recover_subjects.py")
    with open(SUBJECT_FILE) as f:
        groups = json.load(f)["groups"]

    keep = _original_indices(samples)
    print(f"Dropped {len(samples) - len(keep)} pre-augmented images. "
          f"{len(keep)} originals remain.")

    # Every image of a subject goes to exactly one split. Subjects are
    # allocated per class, so the class balance survives the split.
    by_class = {}
    for i in keep:
        path, label = samples[i]
        subject = groups["/".join(path.split(os.sep)[-2:])]
        by_class.setdefault(label, {}).setdefault(subject, []).append(i)

    g = torch.Generator().manual_seed(SEED)
    train_idx, val_idx, test_idx = [], [], []
    for label in sorted(by_class):
        subjects = sorted(by_class[label])
        order = torch.randperm(len(subjects), generator=g).tolist()
        n_test = max(1, int(TEST_FRACTION * len(subjects)))
        n_val = max(1, int(VAL_FRACTION * len(subjects)))
        for rank, k in enumerate(order):
            bucket = (test_idx if rank < n_test
                      else val_idx if rank < n_test + n_val
                      else train_idx)
            bucket.extend(by_class[label][subjects[k]])
        print(f"  class {label}: {len(subjects)} subjects -> "
              f"{len(subjects) - n_test - n_val} train, {n_val} val, {n_test} test")

    torch.save({"train": train_idx, "val": val_idx, "test": test_idx}, SPLIT_FILE)
    print(f"Created a SUBJECT-LEVEL 70/15/15 split and saved it to {SPLIT_FILE}.")
    return train_idx, val_idx, test_idx


def get_data_loaders(data_dir="./Dataset", batch_size=32, channels=3,
                     img_size=224):
    """Returns train_loader, val_loader, test_loader."""
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory '{data_dir}' not found.")

    # Two views of the same folder, differing only in their transform.
    # ImageFolder sorts its file list, so the indices line up exactly.
    train_view = datasets.ImageFolder(
        root=data_dir, transform=_transforms(channels, img_size, True))
    eval_view = datasets.ImageFolder(
        root=data_dir, transform=_transforms(channels, img_size, False))

    train_idx, val_idx, test_idx = _load_or_make_split(train_view.samples)
    sets = [set(train_idx), set(val_idx), set(test_idx)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), \
        "the splits overlap"

    print(f"Train {len(train_idx)}, validation {len(val_idx)}, "
          f"test {len(test_idx)}. Classes: {train_view.classes}")

    return (DataLoader(Subset(train_view, train_idx), batch_size=batch_size,
                       shuffle=True),
            DataLoader(Subset(eval_view, val_idx), batch_size=batch_size,
                       shuffle=False),
            DataLoader(Subset(eval_view, test_idx), batch_size=batch_size,
                       shuffle=False))


def class_counts(data_dir="./Dataset"):
    """Counts per class in the TRAINING split, for class weighting."""
    view = datasets.ImageFolder(root=data_dir)
    train_idx, _, _ = _load_or_make_split(view.samples)
    counts = [0] * len(view.classes)
    for i in train_idx:
        counts[view.samples[i][1]] += 1
    return view.classes, counts
