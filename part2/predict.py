"""Load models/product_classifier.pt and predict the category of a single image file.

This is the exact loading + single-image-prediction path Part 3's
`classify_product_image` tool calls.
"""
import pathlib

import torch
import torch.nn.functional as F
from PIL import Image

from part2.model import ClassifierHead, build_frozen_backbone, build_transform, unfreeze_late_layers

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "product_classifier.pt"


def load_model(model_path: pathlib.Path = DEFAULT_MODEL_PATH):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    # Prefer the backbone weights stored in the checkpoint: that path needs no network.
    # Fall back to torchvision's pretrained download only for older artifacts that were
    # saved without them.
    saved_backbone = checkpoint.get("backbone_state_dict")
    if saved_backbone is not None:
        backbone = build_frozen_backbone(pretrained=False)
        if checkpoint["fine_tuned"]:
            unfreeze_late_layers(backbone)
        backbone.load_state_dict(saved_backbone)
    else:
        backbone = build_frozen_backbone()
        if checkpoint["fine_tuned"]:
            unfreeze_late_layers(backbone)
            backbone.load_state_dict(checkpoint["backbone_state_dict"])
    backbone.eval()

    head = ClassifierHead()
    head.load_state_dict(checkpoint["head_state_dict"])
    head.eval()

    return backbone, head, checkpoint["class_names"]


def predict_image(image_path: str, model_path: pathlib.Path = DEFAULT_MODEL_PATH) -> dict:
    """Single-image prediction. Returns {"label": str, "confidence": float}."""
    backbone, head, class_names = load_model(model_path)
    transform = build_transform()

    image = Image.open(image_path)
    tensor = transform(image).unsqueeze(0)  # add batch dim

    with torch.no_grad():
        features = backbone(tensor)
        logits = head(features)
        probs = F.softmax(logits, dim=1).squeeze(0)
        pred_idx = int(probs.argmax().item())
        confidence = float(probs[pred_idx].item())

    return {"label": class_names[pred_idx], "confidence": confidence}


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m part2.predict <image_path>")
        sys.exit(1)
    result = predict_image(sys.argv[1])
    print(result)
