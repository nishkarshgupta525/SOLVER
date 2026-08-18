import pathlib
import time

import torch
from torch.utils.data import DataLoader

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "data" / "features_cache"


def extract_features(backbone, dataset, split_name: str, batch_size: int = 256, num_workers: int = 0):
    """Run the frozen backbone once over `dataset`, cache (features, labels) to disk,
    and return them as tensors. Reuses the on-disk cache on subsequent calls so the
    (slow) backbone forward pass never has to be repeated across training epochs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{split_name}_features.pt"
    if cache_path.exists():
        cached = torch.load(cache_path)
        print(f"[{split_name}] loaded cached features: {cached['features'].shape}")
        return cached["features"], cached["labels"]

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    all_features = []
    all_labels = []
    device = torch.device("cpu")
    backbone = backbone.to(device)
    backbone.eval()

    start = time.time()
    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            images = images.to(device)
            feats = backbone(images)
            all_features.append(feats.cpu())
            all_labels.append(labels)
            if i % 20 == 0:
                elapsed = time.time() - start
                print(f"[{split_name}] batch {i}/{len(loader)} elapsed={elapsed:.1f}s")

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    elapsed = time.time() - start
    print(f"[{split_name}] extracted features {features.shape} in {elapsed:.1f}s")

    torch.save({"features": features, "labels": labels}, cache_path)
    return features, labels
