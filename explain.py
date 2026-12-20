"""Grad-CAM, implemented directly with PyTorch hooks.

No cv2 and no grad-cam package. The whole method is about forty lines:
capture the last convolutional block's activations and the gradients
flowing back into them, weight each channel by its mean gradient, sum,
and keep the positive part.

A WORD ON WHAT THIS SHOWS. The corrected model classifies 16 of 25
held-out patients (Fisher p = 0.21), which is not distinguishable from the
majority-class baseline. So this heatmap shows where a weak classifier puts
its attention. It is NOT evidence that the model has found cortical atrophy
or any other pathology, and it should not be captioned that way.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import IMAGENET_MEAN, IMAGENET_STD
from model import ARCHITECTURES, build_model, gradcam_target_layers

CHECKPOINT = "best_model.pth"
OUT = "gradcam_result.jpg"


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "cnn")
    classes = ckpt.get("classes", ["Demented", "NonDemented"])
    model = build_model(arch, num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, arch, classes


def prepare(image_path, spec, device):
    """Exactly the preprocessing dataset.py applies at evaluation time."""
    size = spec["img_size"]
    grey = Image.open(image_path).convert("L").resize((size, size), Image.BILINEAR)
    scaled = torch.tensor(np.asarray(grey, dtype=np.float32) / 255.0)
    if spec["channels"] == 3:
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        x = ((scaled.unsqueeze(0).repeat(3, 1, 1) - mean) / std).unsqueeze(0)
    else:
        x = scaled.unsqueeze(0).unsqueeze(0)
    return x.to(device), np.asarray(grey, dtype=np.float32) / 255.0


def grad_cam(model, layer, x, class_index=None):
    """Returns (heatmap in [0,1] at input resolution, predicted index, probs)."""
    captured = {}

    def forward_hook(_module, _inputs, output):
        captured["activations"] = output
        output.register_hook(lambda grad: captured.__setitem__("grads", grad))

    handle = layer.register_forward_hook(forward_hook)
    try:
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        target = int(logits.argmax(1).item()) if class_index is None else class_index
        model.zero_grad(set_to_none=True)
        logits[0, target].backward()
    finally:
        handle.remove()

    activations = captured["activations"][0]          # channels, h, w
    gradients = captured["grads"][0]                  # channels, h, w
    weights = gradients.mean(dim=(1, 2))              # one weight per channel
    cam = torch.relu((weights[:, None, None] * activations).sum(0))

    cam = F.interpolate(cam[None, None], size=x.shape[-2:],
                        mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    span = cam.max() - cam.min()
    return (cam - cam.min()) / span if span > 0 else np.zeros_like(cam)


def generate_heatmap(image_path, model_path=CHECKPOINT):
    device = torch.device("cpu")        # attribution is cheap and safest on CPU
    model, arch, classes = load_model(model_path, device)
    spec = ARCHITECTURES[arch]
    layer = gradcam_target_layers(model, arch)[0]

    x, grey = prepare(image_path, spec, device)
    with torch.no_grad():
        logits = model(x)
        predicted = int(logits.argmax(1).item())
        confidence = float(torch.softmax(logits, 1)[0, predicted])
    cam = grad_cam(model, layer, x)

    heat = plt.get_cmap("jet")(cam)[..., :3]
    base = np.repeat(grey[..., None], 3, axis=2)
    overlay = np.clip(0.55 * base + 0.45 * heat, 0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(grey, cmap="gray")
    axes[0].set_title("MRI slice")
    axes[1].imshow(overlay)
    axes[1].set_title(f"Grad-CAM  |  predicted {classes[predicted]} "
                      f"({confidence*100:.0f}%)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.025,
             "Where a weak classifier looks, not evidence of pathology. "
             "Note the attention outside the skull.",
             ha="center", fontsize=9, color="0.35")
    fig.savefig(OUT, dpi=140)
    print(f"Predicted {classes[predicted]} at {confidence*100:.1f}% confidence")
    print(f"Saved {OUT}")


def pick_original(folder="Dataset/Demented"):
    """An ORIGINAL image, never one of the pre-augmented UUID copies."""
    import re
    for name in sorted(os.listdir(folder)):
        if (name.lower().endswith((".jpg", ".jpeg", ".png"))
                and not re.match(r'^[0-9a-f]{8}-', name, re.I)):
            return os.path.join(folder, name)
    raise FileNotFoundError(f"No original images found in {folder}")


if __name__ == "__main__":
    path = pick_original()
    print(f"Explaining: {path}")
    generate_heatmap(path)
