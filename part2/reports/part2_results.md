# Part 2 Results

## Task 1: Data splits

- Train split: 54000 images
- Validation split: 6000 images (stratified out of the 60,000-image train split, >= 5000 required)
- Test split: 10000 images (untouched until final evaluation)

## Task 2: Preprocessing

Grayscale channel replicated to 3 channels, resized to 224x224 (ResNet-18's ImageNet input size), normalized with ImageNet mean=[0.485, 0.456, 0.406] / std=[0.229, 0.224, 0.225].

## Task 3: Transfer-learning model (feature extraction)

- Backbone: pretrained ResNet-18 (ImageNet1K weights), early+middle+late layers frozen initially
- Head: single Linear(512, 10) layer
- Optimizer: Adam, lr=0.001
- Batch size: 256
- Epochs: 30
- Speed strategy: frozen backbone features cached once (data/features_cache/), head trained only on cached 512-d feature vectors

### Feature-extraction training curve (last 5 epochs)

| epoch | train_loss | val_acc |
|---|---|---|
| 26 | 0.2620 | 0.8978 |
| 27 | 0.2616 | 0.9007 |
| 28 | 0.2596 | 0.8970 |
| 29 | 0.2591 | 0.8992 |
| 30 | 0.2586 | 0.9007 |

- Final feature-extraction validation accuracy: 0.9007

## Task 4: Fine-tuning

Not performed -- feature-extraction validation accuracy (0.9007) already cleared the 0.8 threshold, so fine-tuning was skipped per the brief's instruction not to waste time fine-tuning when feature extraction already clears 80%.

## Task 5: Test-set evaluation

- **Test accuracy: 0.8902**

### Confusion matrix (rows=true, cols=predicted)

| true\pred | T-shirt/top | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Ankle boot |
|---|---|---|---|---|---|---|---|---|---|---|
| T-shirt/top | 840 | 4 | 23 | 27 | 4 | 1 | 96 | 0 | 4 | 1 |
| Trouser | 1 | 974 | 4 | 16 | 1 | 1 | 3 | 0 | 0 | 0 |
| Pullover | 13 | 0 | 873 | 5 | 60 | 0 | 48 | 0 | 1 | 0 |
| Dress | 22 | 7 | 21 | 860 | 34 | 0 | 55 | 0 | 1 | 0 |
| Coat | 0 | 0 | 63 | 25 | 825 | 0 | 84 | 0 | 3 | 0 |
| Sandal | 0 | 0 | 0 | 0 | 0 | 957 | 1 | 27 | 2 | 13 |
| Shirt | 120 | 0 | 55 | 30 | 97 | 1 | 691 | 0 | 5 | 1 |
| Sneaker | 0 | 0 | 0 | 0 | 0 | 21 | 0 | 944 | 2 | 33 |
| Bag | 2 | 0 | 2 | 2 | 1 | 2 | 9 | 0 | 981 | 1 |
| Ankle boot | 0 | 0 | 0 | 0 | 1 | 12 | 0 | 29 | 1 | 957 |

### Per-class precision / recall

| class | precision | recall | support |
|---|---|---|---|
| T-shirt/top | 0.8417 | 0.8400 | 1000 |
| Trouser | 0.9888 | 0.9740 | 1000 |
| Pullover | 0.8386 | 0.8730 | 1000 |
| Dress | 0.8912 | 0.8600 | 1000 |
| Coat | 0.8065 | 0.8250 | 1000 |
| Sandal | 0.9618 | 0.9570 | 1000 |
| Shirt | 0.7001 | 0.6910 | 1000 |
| Sneaker | 0.9440 | 0.9440 | 1000 |
| Bag | 0.9810 | 0.9810 | 1000 |
| Ankle boot | 0.9513 | 0.9570 | 1000 |

## Task 6: Confusion-pair diagnosis

- **T-shirt/top <-> Shirt** (216 total misclassifications between the two, read directly from the confusion matrix above): Both are upper-body garments photographed flat in grayscale at low (28x28) resolution; a Shirt's collar and button placket -- the main visual cues that distinguish it from a T-shirt -- become nearly invisible at this resolution, leaving the model to rely mostly on the shared rectangular torso silhouette both classes have in common.

- **Coat <-> Shirt** (181 total misclassifications between the two, read directly from the confusion matrix above): Shirt and Coat share a boxy upper-body silhouette with sleeves, and at 28x28 grayscale resolution the finer cues that separate a lightweight shirt from a heavier coat -- fabric texture, layering, collar structure -- are not resolvable, so the model confuses them based on overall outline alone.

## Task 7: Saved artifact

- Saved to `models/product_classifier.pt` (fine_tuned=False, backbone weights included so the artifact loads with no network access)
- Load + single-image predict: see `part2/predict.py::predict_image()`, which is what Part 3's `classify_product_image` tool calls.

## Task 8: Exported sample images

| filename | true_label |
|---|---|
| 00_t-shirt_top.png | T-shirt/top |
| 01_trouser.png | Trouser |
| 02_pullover.png | Pullover |
| 03_dress.png | Dress |
| 04_coat.png | Coat |
| 05_sandal.png | Sandal |
| 06_shirt.png | Shirt |
| 07_sneaker.png | Sneaker |
| 08_bag.png | Bag |
| 09_ankle_boot.png | Ankle boot |
