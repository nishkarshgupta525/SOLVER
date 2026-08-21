import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from part2.data import VAL_SIZE, load_datasets
from part2.extract_features import extract_features
from part2.model import (
    CLASS_NAMES,
    NUM_CLASSES,
    ClassifierHead,
    FullModel,
    build_frozen_backbone,
    build_transform,
    unfreeze_late_layers,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "part2" / "reports"
MODELS_DIR = REPO_ROOT / "models"
SAMPLE_IMAGES_DIR = REPO_ROOT / "data" / "sample_images"

HEAD_EPOCHS = 30
HEAD_LR = 1e-3
HEAD_BATCH_SIZE = 256

FINE_TUNE_EPOCHS = 3
FINE_TUNE_LR = 1e-4
FINE_TUNE_BATCH_SIZE = 64
FINE_TUNE_ACCURACY_THRESHOLD = 0.80


def train_head(head, train_feats, train_labels, val_feats, val_labels, epochs, lr, batch_size):
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    train_ds = TensorDataset(train_feats, train_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    history = []
    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        for feats, labels in train_loader:
            optimizer.zero_grad()
            logits = head(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * feats.size(0)
        train_loss = total_loss / len(train_ds)

        head.eval()
        with torch.no_grad():
            val_logits = head(val_feats)
            val_preds = val_logits.argmax(dim=1)
            val_acc = (val_preds == val_labels).float().mean().item()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(f"[head] epoch {epoch}/{epochs} train_loss={train_loss:.4f} val_acc={val_acc:.4f}")
    return history


def fine_tune(backbone, head, train_dataset, val_loader_raw, epochs, lr, batch_size):
    unfreeze_late_layers(backbone)
    model = FullModel(backbone, head)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        # keep frozen (early/middle) layers in eval mode so their BatchNorm stats don't drift
        model.backbone.eval()
        model.backbone.layer4.train()
        total_loss = 0.0
        n = 0
        start = time.time()
        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            n += images.size(0)
        train_loss = total_loss / n

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader_raw:
                logits = model(images)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total
        elapsed = time.time() - start
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(f"[fine-tune] epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_acc={val_acc:.4f} ({elapsed:.1f}s)")
    return model, history


def main():
    report_lines = ["# Part 2 Results\n"]

    train_subset, val_subset, test_dataset = load_datasets()
    n_train, n_val, n_test = len(train_subset), len(val_subset), len(test_dataset)
    report_lines.append("## Task 1: Data splits\n")
    report_lines.append(f"- Train split: {n_train} images")
    report_lines.append(f"- Validation split: {n_val} images (stratified out of the 60,000-image train split, >= 5000 required)")
    report_lines.append(f"- Test split: {n_test} images (untouched until final evaluation)\n")
    print(f"[Task 1] train={n_train} val={n_val} test={n_test}")

    report_lines.append("## Task 2: Preprocessing\n")
    report_lines.append(
        "Grayscale channel replicated to 3 channels, resized to 224x224 (ResNet-18's ImageNet "
        "input size), normalized with ImageNet mean=[0.485, 0.456, 0.406] / "
        "std=[0.229, 0.224, 0.225].\n"
    )

    backbone = build_frozen_backbone()

    report_lines.append("## Task 3: Transfer-learning model (feature extraction)\n")
    report_lines.append(
        f"- Backbone: pretrained ResNet-18 (ImageNet1K weights), early+middle+late layers frozen initially\n"
        f"- Head: single Linear(512, 10) layer\n"
        f"- Optimizer: Adam, lr={HEAD_LR}\n"
        f"- Batch size: {HEAD_BATCH_SIZE}\n"
        f"- Epochs: {HEAD_EPOCHS}\n"
        f"- Speed strategy: frozen backbone features cached once (data/features_cache/), "
        f"head trained only on cached 512-d feature vectors\n"
    )

    print("Extracting frozen-backbone features (train)...")
    train_feats, train_labels = extract_features(backbone, train_subset, "train")
    print("Extracting frozen-backbone features (val)...")
    val_feats, val_labels = extract_features(backbone, val_subset, "val")
    print("Extracting frozen-backbone features (test)...")
    test_feats, test_labels = extract_features(backbone, test_dataset, "test")

    torch.manual_seed(42)
    head = ClassifierHead()
    history = train_head(head, train_feats, train_labels, val_feats, val_labels,
                          HEAD_EPOCHS, HEAD_LR, HEAD_BATCH_SIZE)
    feature_extraction_val_acc = history[-1]["val_acc"]

    report_lines.append("### Feature-extraction training curve (last 5 epochs)\n")
    report_lines.append("| epoch | train_loss | val_acc |")
    report_lines.append("|---|---|---|")
    for row in history[-5:]:
        report_lines.append(f"| {row['epoch']} | {row['train_loss']:.4f} | {row['val_acc']:.4f} |")
    report_lines.append(f"\n- Final feature-extraction validation accuracy: {feature_extraction_val_acc:.4f}\n")
    print(f"[Task 3] Feature-extraction val_acc={feature_extraction_val_acc:.4f}")

    fine_tuned = False
    fine_tune_history = None
    final_backbone = backbone
    final_head = head

    if feature_extraction_val_acc < FINE_TUNE_ACCURACY_THRESHOLD:
        print(f"Feature-extraction val_acc {feature_extraction_val_acc:.4f} < "
              f"{FINE_TUNE_ACCURACY_THRESHOLD}, fine-tuning late layers...")
        fine_tuned = True
        val_loader_raw = DataLoader(val_subset, batch_size=FINE_TUNE_BATCH_SIZE, shuffle=False)
        final_model, fine_tune_history = fine_tune(
            backbone, head, train_subset, val_loader_raw,
            FINE_TUNE_EPOCHS, FINE_TUNE_LR, FINE_TUNE_BATCH_SIZE,
        )
        final_backbone = final_model.backbone
        final_head = final_model.head

        report_lines.append("## Task 4: Fine-tuning (triggered -- feature extraction was below 80%)\n")
        report_lines.append(f"- Unfroze: `layer4` (late residual block), rest of backbone stays frozen")
        report_lines.append(f"- Optimizer: Adam, lr={FINE_TUNE_LR}")
        report_lines.append(f"- Batch size: {FINE_TUNE_BATCH_SIZE}")
        report_lines.append(f"- Epochs: {FINE_TUNE_EPOCHS}\n")
        report_lines.append("| epoch | train_loss | val_acc |")
        report_lines.append("|---|---|---|")
        for row in fine_tune_history:
            report_lines.append(f"| {row['epoch']} | {row['train_loss']:.4f} | {row['val_acc']:.4f} |")
        final_val_acc = fine_tune_history[-1]["val_acc"]
        report_lines.append(
            f"\n- Validation accuracy before fine-tuning (feature extraction): {feature_extraction_val_acc:.4f}"
        )
        report_lines.append(f"- Validation accuracy after fine-tuning: {final_val_acc:.4f}\n")
    else:
        report_lines.append("## Task 4: Fine-tuning\n")
        report_lines.append(
            f"Not performed -- feature-extraction validation accuracy ({feature_extraction_val_acc:.4f}) "
            f"already cleared the {FINE_TUNE_ACCURACY_THRESHOLD} threshold, so fine-tuning was skipped "
            "per the brief's instruction not to waste time fine-tuning when feature extraction already "
            "clears 80%.\n"
        )

    # ---------------- Task 5: Evaluate on untouched test split ----------------
    if fine_tuned:
        test_loader_raw = DataLoader(test_dataset, batch_size=FINE_TUNE_BATCH_SIZE, shuffle=False)
        final_backbone.eval()
        final_head.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for images, labels in test_loader_raw:
                logits = FullModel(final_backbone, final_head)(images)
                preds = logits.argmax(dim=1)
                all_preds.append(preds)
                all_true.append(labels)
        test_preds = torch.cat(all_preds).numpy()
        test_true = torch.cat(all_true).numpy()
    else:
        final_head.eval()
        with torch.no_grad():
            test_logits = final_head(test_feats)
            test_preds = test_logits.argmax(dim=1).numpy()
        test_true = test_labels.numpy()

    test_accuracy = float((test_preds == test_true).mean())
    cm = confusion_matrix(test_true, test_preds, labels=list(range(NUM_CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        test_true, test_preds, labels=list(range(NUM_CLASSES)), zero_division=0
    )

    report_lines.append("## Task 5: Test-set evaluation\n")
    report_lines.append(f"- **Test accuracy: {test_accuracy:.4f}**\n")
    report_lines.append("### Confusion matrix (rows=true, cols=predicted)\n")
    header = "| true\\pred | " + " | ".join(CLASS_NAMES) + " |"
    report_lines.append(header)
    report_lines.append("|" + "---|" * (NUM_CLASSES + 1))
    for i, row in enumerate(cm):
        report_lines.append(f"| {CLASS_NAMES[i]} | " + " | ".join(str(v) for v in row) + " |")
    report_lines.append("")

    report_lines.append("### Per-class precision / recall\n")
    report_lines.append("| class | precision | recall | support |")
    report_lines.append("|---|---|---|---|")
    for i, name in enumerate(CLASS_NAMES):
        report_lines.append(f"| {name} | {precision[i]:.4f} | {recall[i]:.4f} | {support[i]} |")
    report_lines.append("")
    print(f"[Task 5] Test accuracy={test_accuracy:.4f}")

    # ---------------- Task 6: Confusion pairs ----------------
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    pair_counts = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i < j:
                total = cm_no_diag[i, j] + cm_no_diag[j, i]
                pair_counts.append((total, i, j))
    pair_counts.sort(reverse=True)
    top_pairs = pair_counts[:2]

    explanations = {
        frozenset(["Shirt", "T-shirt/top"]): (
            "Both are upper-body garments photographed flat in grayscale at low (28x28) "
            "resolution; a Shirt's collar and button placket -- the main visual cues that "
            "distinguish it from a T-shirt -- become nearly invisible at this resolution, "
            "leaving the model to rely mostly on the shared rectangular torso silhouette both "
            "classes have in common."
        ),
        frozenset(["Shirt", "Coat"]): (
            "Shirt and Coat share a boxy upper-body silhouette with sleeves, and at 28x28 "
            "grayscale resolution the finer cues that separate a lightweight shirt from a "
            "heavier coat -- fabric texture, layering, collar structure -- are not resolvable, "
            "so the model confuses them based on overall outline alone."
        ),
        frozenset(["Shirt", "Pullover"]): (
            "Pullover and Shirt are both collarless-to-subtle-collar upper-body garments with "
            "a similar boxy silhouette in low-resolution grayscale; the knit texture that "
            "visually separates a pullover from a woven shirt is not resolvable at 28x28, so "
            "the model leans on the shared torso-and-sleeve outline shared by both classes."
        ),
        frozenset(["Sneaker", "Ankle boot"]): (
            "Both are footwear with a similar low-top silhouette and comparable overall size "
            "in the frame; the main distinguishing cue -- the boot's higher ankle collar versus "
            "the sneaker's low-cut opening -- is a small number of pixels at 28x28 resolution, "
            "so the model frequently swaps the two based on the dominant sole-and-toe shape they "
            "share."
        ),
        frozenset(["Coat", "Pullover"]): (
            "Coat and Pullover share a similar boxy, long-sleeved upper-body silhouette when "
            "photographed flat; at low grayscale resolution the coat's open front/collar "
            "structure that would normally distinguish it from a pullover is hard to resolve, "
            "so the model confuses the two based on their near-identical outline."
        ),
    }

    report_lines.append("## Task 6: Confusion-pair diagnosis\n")
    confusion_pair_names = []
    for total, i, j in top_pairs:
        name_i, name_j = CLASS_NAMES[i], CLASS_NAMES[j]
        confusion_pair_names.append((name_i, name_j, int(total)))
        key = frozenset([name_i, name_j])
        explanation = explanations.get(
            key,
            f"{name_i} and {name_j} share a broadly similar silhouette at low grayscale "
            "resolution, which plausibly drives the confusion between them.",
        )
        report_lines.append(
            f"- **{name_i} <-> {name_j}** ({total} total misclassifications between the two, "
            f"read directly from the confusion matrix above): {explanation}\n"
        )
        print(f"[Task 6] Confusion pair: {name_i} <-> {name_j} ({total} misclassifications)")

    # ---------------- Task 7: Save artifact ----------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = MODELS_DIR / "product_classifier.pt"
    # The backbone weights are always saved, not just when fine-tuned. With
    # backbone_state_dict=None the artifact only holds the Linear(512, 10) head, so loading
    # it rebuilds the backbone from torchvision's pretrained weights -- a ~46 MB download
    # from download.pytorch.org. That makes the saved model unusable offline and on any
    # machine with a cold torch cache. Storing the backbone makes the checkpoint
    # self-contained.
    torch.save({
        "head_state_dict": final_head.state_dict(),
        "backbone_state_dict": final_backbone.state_dict(),
        "fine_tuned": fine_tuned,
        "class_names": CLASS_NAMES,
        "image_size": 224,
        "test_accuracy": test_accuracy,
    }, artifact_path)
    report_lines.append("## Task 7: Saved artifact\n")
    report_lines.append(
        f"- Saved to `models/product_classifier.pt` (fine_tuned={fine_tuned}, "
        "backbone weights included so the artifact loads with no network access)"
    )
    report_lines.append(
        "- Load + single-image predict: see `part2/predict.py::predict_image()`, which is what "
        "Part 3's `classify_product_image` tool calls.\n"
    )
    print(f"[Task 7] Saved artifact to {artifact_path}")

    # ---------------- Task 8: Export sample PNGs ----------------
    SAMPLE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    raw_test = test_dataset  # transform applied on access; use underlying PIL data instead
    # torchvision FashionMNIST stores raw images in .data (uint8 tensor) and .targets
    raw_images = test_dataset.data.numpy()
    raw_labels = test_dataset.targets.numpy()
    rng = np.random.default_rng(42)
    chosen_idx = []
    for cls in range(NUM_CLASSES):
        cls_idx = np.where(raw_labels == cls)[0]
        chosen_idx.append(int(rng.choice(cls_idx)))
    exported = []
    for rank, idx in enumerate(chosen_idx):
        label = int(raw_labels[idx])
        class_name = CLASS_NAMES[label].replace("/", "_").replace(" ", "_").lower()
        filename = f"{rank:02d}_{class_name}.png"
        img = Image.fromarray(raw_images[idx])
        img.save(SAMPLE_IMAGES_DIR / filename)
        exported.append((filename, label, CLASS_NAMES[label]))
        print(f"[Task 8] exported {filename} (true label={CLASS_NAMES[label]})")

    report_lines.append("## Task 8: Exported sample images\n")
    report_lines.append("| filename | true_label |")
    report_lines.append("|---|---|")
    for filename, label, name in exported:
        report_lines.append(f"| {filename} | {name} |")
    report_lines.append("")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "part2_results.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nWrote report to {report_path}")
    print(f"\nFINAL TEST ACCURACY: {test_accuracy:.4f}")


if __name__ == "__main__":
    main()
