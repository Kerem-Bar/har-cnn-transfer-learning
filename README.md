# Human Activity Recognition from RGB Images: A Comparative Evaluation of CNN Architectures

An empirical Deep Learning research pipeline benchmarking four Convolutional Neural Network (CNN) architectures for four-class Human Activity Recognition (HAR) from static RGB images (`N = 18,000`, [Kaggle HAR dataset](https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label)), progressing from from-scratch CNNs to frozen and partially fine-tuned `MobileNetV2` transfer learning.

![](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)
![](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-CNN%20%26%20MobileNetV2-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![](https://img.shields.io/badge/Task-4--Class%20HAR-1B365D?style=flat)
![](https://img.shields.io/badge/Split-Stratified%2080%2F20%20(SEED%3D42)-2E7D32?style=flat)
![](https://img.shields.io/badge/Best%20Test%20Acc-75.64%25-44cc11?style=flat)
![](https://img.shields.io/badge/Project-Completed-44cc11?style=flat)

## Project Overview

Automated Human Activity Recognition (HAR) from static images supports behavioral analytics across social media and wellness workflows by characterizing daily routines and work–rest balance. This study formulates HAR as a four-class supervised RGB image classification task over the [Kaggle HAR dataset](https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label) (`N = 18,000` images across 15 original action category labels consolidated into `sport_activities`, `work_activities`, `leisure_activities`, and `social_activities`), comparing generalization, training stability, and deployment trade-offs across four CNN configurations.

---

## Repository Structure

    har-cnn-transfer-learning/
    ├── README.md                        # Repository overview, benchmarks & visual diagnostics
    ├── deep_learning_final_project.py   # Clean, reproducible training & evaluation script
    ├── report.pdf                       # Final academic report (exported from Overleaf LaTeX)
    ├── model_1_loss.png                 # Model 1 training & validation loss curve
    ├── model_1_accuracy.png             # Model 1 training & validation accuracy curve
    ├── model_1_cm.png                   # Model 1 confusion matrix (counts & row recall %)
    ├── model_2_loss.png                 # Model 2 training & validation loss curve
    ├── model_2_accuracy.png             # Model 2 training & validation accuracy curve
    ├── model_2_cm.png                   # Model 2 confusion matrix (counts & row recall %)
    ├── model_3_loss.png                 # Model 3 training & validation loss curve
    ├── model_3_accuracy.png             # Model 3 training & validation accuracy curve
    ├── model_3_cm.png                   # Model 3 confusion matrix (counts & row recall %)
    ├── model_4_loss.png                 # Model 4 training & validation loss curve
    ├── model_4_accuracy.png             # Model 4 training & validation accuracy curve
    ├── model_4_cm.png                   # Model 4 confusion matrix (counts & row recall %)
    └── models_comparison.png            # Cross-model Test Accuracy & Macro F1 bar chart

---

## Dataset & Grouping Architecture

Source dataset: [Kaggle HAR Dataset with Label](https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label) (`archive.zip`). Because the raw archive is too large for GitHub, images and pre-saved CSV splits are not stored in the repository; the 15 original labels are consolidated into four target groups and split 80/20 stratified (`SEED = 42`: `14,400` train / `3,600` test) reproducibly during script execution. This exact same train and test split is held identical across all four evaluated models to ensure a controlled, leak-free comparison.

| Target Group | Merged Original Labels (15) | Train (80%) | Test (20%) | Total Share |
| --- | --- | :---: | :---: | :---: |
| `sport_activities` | `running`, `cycling`, `dancing`, `fighting` | 3,840 | 961 | 4,801 (26.7%) |
| `work_activities` | `using_laptop`, `sitting`, `texting`, `calling` | 3,836 | 959 | 4,795 (26.6%) |
| `leisure_activities` | `sleeping`, `eating`, `drinking`, `listening_to_music` | 3,787 | 946 | 4,733 (26.3%) |
| `social_activities` | `hugging`, `laughing`, `clapping` | 2,937 | 734 | 3,671 (20.4%) |
| **Total** | **All 15 Original Labels** | **14,400** | **3,600** | **18,000 (100.0%)** |

**Validation split:** During training, 10% of the training set (`1,440` images) is reserved for validation via `validation_split=0.1`, leaving `12,960` images for weight updates in all four models.

| Subset | Images | Share of Dataset | Used For |
| --- | :---: | :---: | --- |
| Training (weight updates) | 12,960 | 72% | Learning the model weights |
| Validation | 1,440 | 8% | `EarlyStopping` and selecting the best epoch |
| Test | 3,600 | 20% | Final evaluation only |
| **Total** | **18,000** | **100%** | |

---

## Preprocessing & Scaling Isolation

- **Integrity Audit:** Across all `18,000` images, confirmed `0` corrupted files, consistent RGB color mode, and `606` unique resolutions (most frequent: `(275, 183)` with `4,344` images and `(300, 168)` with `1,446` images).
- **Leak-Free Partitioning:** Metadata from train and test splits was consolidated, mapped to the four target groups, and split 80/20 stratified on the 15 original labels prior to pixel-level transformations. The exact same sample indices are used for every model.
- **Models 1–2 (`X_train_norm`, `X_test_norm`):** Verified RGB, resized to `128×128`, cast to `float32`, normalized per channel to `[0.0, 1.0]` (division by `255.0`), paired with `int64` targets `y_train` and `y_test`.
- **Models 3–4 (`X_train_m3`, `X_test_m3`):** Derived from raw scale via `MobileNetV2` `preprocess_input` to `[-1.0, 1.0]`, keeping the `[0, 1]` arrays untouched for controlled comparison.

---

## Model 1: Baseline CNN Architecture (`baseline_cnn`)

### Architecture
Sequential CNN (`baseline_cnn`) using `padding="valid"` over `(128, 128, 3)` RGB inputs normalized to `[0.0, 1.0]`:
- **Convolutional & Pooling Stages:** Three `3×3` convolutional stages (`32 → 64 → 128` filters with ReLU activations; output shapes `126×126×32`, `61×61×64`, and `28×28×128`), with `MaxPooling2D((2, 2))` after the first two stages (`63×63×32` and `30×30×64`).
- **Classification Head:** `GlobalAveragePooling2D()` forming a `(128,)` descriptor → `Dense(64, relu)` → `Dense(4, softmax)`.
- **Parameters & Training Setup:** `101,764` trainable parameters (`397.52 KB`), `0` non-trainable parameters. Trained with `Adam` (`lr=1e-3`), `sparse_categorical_crossentropy`, `validation_split=0.1`, `batch_size=64`, up to 10 epochs, and `EarlyStopping` (`monitor="val_loss"`, `patience=3`, `restore_best_weights=True`). No normalization or regularization layers were included, establishing a simple initial baseline.

### Results

**Training Dynamics (Loss and Accuracy)**  
Trained across all 10 epochs on `12,960` images, with `1,440` held out for validation (`validation_split=0.1`), without triggering `EarlyStopping`:
- Validation loss decreased monotonically from `1.2975` to `1.1377`.
- Training loss fell from `1.3353` to `1.1313`.
- Training accuracy rose from `34.95%` to `49.45%`, and validation accuracy from `38.68%` to `47.92%`.
- On the held-out test set (`N = 3,600`), Model 1 reached a test loss of **1.1304** and a test accuracy of **49.75%**.
- The narrow train–validation accuracy gap (`1.53` percentage points at Epoch 10) and parallel loss trajectories indicate no overfitting, pointing instead to underfitting and limited representational capacity.

| Loss Curve | Accuracy Curve |
| :---: | :---: |
| ![](model_1_loss.png) | ![](model_1_accuracy.png) |

**Confusion Matrix and Classification Report**

- **Recall.** Recall is highest for `sport_activities` (`65.87%`, `633/961`) and moderate for `work_activities` (`59.54%`, `571/959`), but low for `social_activities` (`39.78%`, `292/734`) and `leisure_activities` (`31.18%`, `295/946`).
- **Precision.** Precision is highest for `sport_activities` (`73.43%`), followed by `leisure_activities` (`46.09%`), `work_activities` (`42.84%`), and `social_activities` (`38.17%`). The model over-predicted `work_activities`: of the `1,333` images predicted as this group, only `571` were correct, while `359` were actually `leisure_activities`, `229` `social_activities`, and `174` `sport_activities`.
- **Main errors.** `leisure_activities` images were predicted as `work_activities` (`359`, `37.95%`) more often than they were classified correctly (`295`, `31.18%`), and a further `222` (`23.47%`) were predicted as `social_activities`. `social_activities` images were also frequently predicted as `work_activities` (`229`, `31.20%`) or `leisure_activities` (`135`, `18.39%`), and `sport_activities` images were most often misclassified as `work_activities` (`174`, `18.11%`).

<p align="center">
  <img src="model_1_cm.png" width="460" alt="Model 1 Confusion Matrix">
</p>

| True \ Pred | Leisure | Social | Sport | Work |
| --- | :---: | :---: | :---: | :---: |
| **Leisure** | 295 (31.18%) | 222 (23.47%) | 70 (7.40%) | 359 (37.95%) |
| **Social** | 135 (18.39%) | 292 (39.78%) | 78 (10.63%) | 229 (31.20%) |
| **Sport** | 78 (8.12%) | 76 (7.91%) | 633 (65.87%) | 174 (18.11%) |
| **Work** | 132 (13.76%) | 175 (18.25%) | 81 (8.45%) | 571 (59.54%) |

| Activity Group | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| `leisure_activities` | 46.09% | 31.18% | 37.20% | 946 |
| `social_activities` | 38.17% | 39.78% | 38.96% | 734 |
| `sport_activities` | 73.43% | 65.87% | 69.45% | 961 |
| `work_activities` | 42.84% | 59.54% | 49.83% | 959 |
| **Accuracy** | | | **49.75%** | 3,600 |
| **Macro avg** | 50.13% | 49.09% | 48.86% | 3,600 |
| **Weighted avg** | 50.91% | 49.75% | 49.53% | 3,600 |

### Key Takeaways and Motivation for Model 2
Model 1's overall test accuracy of `49.75%` is anchored primarily by `sport_activities` (`73.43%` precision, `65.87%` recall) and `work_activities` (`59.54%` recall). However, the low recall of `leisure_activities` (`31.18%`) and `social_activities` (`39.78%`), together with their strong spillover into `work_activities` (reducing its precision to `42.84%`), indicates insufficient spatial and contextual feature discrimination in the baseline architecture. Model 2 therefore introduces targeted architectural modifications aimed at capturing richer spatial cues to reduce cross-class confusion.

---

## Model 2: Deeper Regularized CNN Architecture (`deeper_cnn_bn_dropout`)

### Architecture
Sequential CNN (`deeper_cnn_bn_dropout`) over `(128, 128, 3)` RGB inputs (`X_train_norm` / `X_test_norm` normalized to `[0.0, 1.0]`):
- **Convolutional & Pooling Stages:** Four `3×3` convolutional stages (`32 → 64 → 128 → 128` filters) with `padding="same"`, `use_bias=False`, `BatchNormalization`, and ReLU activations, with `MaxPooling2D((2, 2))` after the first, second, and fourth convolutional layers to preserve spatial dimensions longer.
- **Classification Head:** `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(64, relu)` → `Dropout(0.2)` → `Dense(4, softmax)`.
- **Parameters & Training Setup:** `250,404` total parameters (`249,700` trainable, `704` non-trainable). Trained with `Adam` (`lr=1e-3`), `sparse_categorical_crossentropy`, `validation_split=0.1`, `batch_size=32`, up to 10 epochs, `EarlyStopping` (`monitor="val_loss"`, `patience=3`, `restore_best_weights=True`), and `ModelCheckpoint` (`save_best_only=True`).

### Results

**Training Dynamics (Loss and Accuracy)**  
Training accuracy increased steadily from `38.58%` (Epoch 1) to `52.37%` (Epoch 8), while training loss declined from `1.3065` to `1.0634`. Validation metrics fluctuated sharply, reaching their best values at Epoch 5 (`val_loss=1.2264`, `val_accuracy=43.40%`) before spiking to `val_loss=2.6426` at Epoch 7. `EarlyStopping` halted training at Epoch 8 and restored the Epoch 5 weights, yielding a test loss of **1.2228** and a test accuracy of **44.36%** on the held-out test set (`N = 3,600`).

| Loss Curve | Accuracy Curve |
| :---: | :---: |
| ![](model_2_loss.png) | ![](model_2_accuracy.png) |

**Confusion Matrix and Classification Report**

- **Recall.** Relative to Model 1, recall improved slightly for `work_activities` (`59.54% → 62.88%`, `603/959`) and `leisure_activities` (`31.18% → 34.99%`, `331/946`), but dropped sharply for `sport_activities` (`65.87% → 44.95%`, `432/961`) and also declined for `social_activities` (`39.78% → 31.47%`, `231/734`).
- **Precision.** Precision rose for `sport_activities` (`73.43% → 78.69%`) but fell for `leisure_activities` (`46.09% → 32.04%`). Of the `1,033` images predicted as `leisure_activities`, only `331` were correct, while `274` were actually `sport_activities`, `229` `social_activities`, and `199` `work_activities`. Precision remained nearly unchanged for `social_activities` (`38.17% → 38.69%`) and `work_activities` (`42.84% → 42.43%`).
- **Main errors.** `leisure_activities` images were predicted as `work_activities` (`353`, `37.32%`) more often than they were classified correctly (`331`, `34.99%`). `social_activities` images were split almost evenly between the correct group (`231`, `31.47%`), `leisure_activities` (`229`, `31.20%`), and `work_activities` (`226`, `30.79%`).

<p align="center">
  <img src="model_2_cm.png" width="460" alt="Model 2 Confusion Matrix">
</p>

| True \ Pred | Leisure | Social | Sport | Work |
| --- | :---: | :---: | :---: | :---: |
| **Leisure** | 331 (34.99%) | 224 (23.68%) | 38 (4.02%) | 353 (37.32%) |
| **Social** | 229 (31.20%) | 231 (31.47%) | 48 (6.54%) | 226 (30.79%) |
| **Sport** | 274 (28.51%) | 16 (1.66%) | 432 (44.95%) | 239 (24.87%) |
| **Work** | 199 (20.75%) | 126 (13.14%) | 31 (3.23%) | 603 (62.88%) |

| Activity Group | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| `leisure_activities` | 32.04% | 34.99% | 33.45% | 946 |
| `social_activities` | 38.69% | 31.47% | 34.71% | 734 |
| `sport_activities` | 78.69% | 44.95% | 57.22% | 961 |
| `work_activities` | 42.43% | 62.88% | 50.67% | 959 |
| **Accuracy** | | | **44.36%** | 3,600 |
| **Macro avg** | 47.96% | 43.57% | 44.01% | 3,600 |
| **Weighted avg** | 48.62% | 44.36% | 44.64% | 3,600 |

### Key Takeaways and Motivation for Model 3
Although Model 2 achieved higher peak training accuracy than Model 1 (`52.37%` vs. `49.45%`), it did not translate into higher held-out test accuracy (`44.36%` vs. `49.75%`), likely related to validation volatility under `BatchNormalization`, `batch_size=32`, and a fixed `lr=1e-3`. Because both from-scratch CNNs remained below 50% test accuracy with substantial cross-class confusion, Model 3 transitions to transfer learning using a frozen ImageNet `MobileNetV2` backbone, with each subsequent model compared primarily against the preceding one.

---

## Model 3: Transfer Learning (`model_3_mobilenetv2_fe`)

### Architecture
Functional API model (`model_3_mobilenetv2_fe`) using a pretrained ImageNet `MobileNetV2` backbone (`include_top=False`, `weights="imagenet"`, `input_shape=(128, 128, 3)`):
- **Dedicated Preprocessing:** Uses `X_train_m3` and `X_test_m3` scaled to `[-1.0, 1.0]` via `preprocess_input` on `[0, 255]` inputs, keeping the `[0, 1]` arrays of Models 1 and 2 untouched.
- **Frozen Backbone & Head:** The backbone is frozen (`backbone_m3.trainable = False`) and called with `training=False`, followed by `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(4, softmax)`.
- **Parameters & Training Setup:** `2,263,108` total parameters (`2,257,984` non-trainable, `5,124` trainable). Trained with `Adam` (`lr=1e-3`), `sparse_categorical_crossentropy`, `validation_split=0.1`, `batch_size=32`, up to 10 epochs, and `EarlyStopping` (`monitor="val_loss"`, `patience=3`, `restore_best_weights=True`).

### Results

**Training Dynamics (Loss and Accuracy)**  
Training accuracy rose from `62.48%` at Epoch 1 (`loss=0.9501`) to `71.88%` at Epoch 3 (`loss=0.7136`) and reached `72.76%` by Epoch 9 (`loss=0.6901`). Validation accuracy peaked at Epoch 6 (`val_loss=0.7470`, `val_accuracy=69.86%`) before dipping slightly across Epochs 7–9 (`68.89%`, `68.75%`, `68.54%`). `EarlyStopping` halted training at Epoch 9 and restored the Epoch 6 weights, yielding a test loss of **0.6996** and a test accuracy of **71.06%** (`+26.70` percentage points over Model 2).

| Loss Curve | Accuracy Curve |
| :---: | :---: |
| ![](model_3_loss.png) | ![](model_3_accuracy.png) |

**Confusion Matrix and Classification Report**

- **Recall.** Relative to Model 2, recall improved markedly for all four groups: `leisure_activities` (`34.99% → 62.47%`, `591/946`), `social_activities` (`31.47% → 54.63%`, `401/734`), `sport_activities` (`44.95% → 88.03%`, `846/961`), and `work_activities` (`62.88% → 75.08%`, `720/959`).
- **Precision.** Precision rose for all four groups: `leisure_activities` (`32.04% → 66.26%`), `social_activities` (`38.69% → 67.74%`), `sport_activities` (`78.69% → 89.90%`), and `work_activities` (`42.43% → 61.28%`). It remains lowest for `work_activities`: of the `1,175` images predicted as this group, `720` were correct.
- **Main errors.** Fewer images were misclassified as `work_activities`, most sharply for `sport_activities` (`239 → 35` samples, `24.87% → 3.64%`), but also for `leisure_activities` (`353 → 245` samples, `37.32% → 25.90%`) and `social_activities` (`226 → 175` samples, `30.79% → 23.84%`). Misclassification of `sport_activities` as `leisure_activities` also fell sharply (`274 → 50` samples, `28.51% → 5.20%`). The largest remaining error is `leisure_activities` predicted as `work_activities`.

<p align="center">
  <img src="model_3_cm.png" width="460" alt="Model 3 Confusion Matrix">
</p>

| True \ Pred | Leisure | Social | Sport | Work |
| --- | :---: | :---: | :---: | :---: |
| **Leisure** | 591 (62.47%) | 93 (9.83%) | 17 (1.80%) | 245 (25.90%) |
| **Social** | 121 (16.49%) | 401 (54.63%) | 37 (5.04%) | 175 (23.84%) |
| **Sport** | 50 (5.20%) | 30 (3.12%) | 846 (88.03%) | 35 (3.64%) |
| **Work** | 130 (13.56%) | 68 (7.09%) | 41 (4.28%) | 720 (75.08%) |

| Activity Group | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| `leisure_activities` | 66.26% | 62.47% | 64.31% | 946 |
| `social_activities` | 67.74% | 54.63% | 60.48% | 734 |
| `sport_activities` | 89.90% | 88.03% | 88.96% | 961 |
| `work_activities` | 61.28% | 75.08% | 67.48% | 959 |
| **Accuracy** | | | **71.06%** | 3,600 |
| **Macro avg** | 71.29% | 70.05% | 70.31% | 3,600 |
| **Weighted avg** | 71.54% | 71.06% | 70.95% | 3,600 |

### Key Takeaways and Motivation for Model 4
Using a frozen, pretrained `MobileNetV2` backbone raised test accuracy from `44.36%` (Model 2) to `71.06%` while keeping backbone weights fixed. Model 4 therefore introduces partial fine-tuning of the upper `MobileNetV2` layers at a low learning rate to adapt high-level representations directly to human activities.

---

## Model 4: Transfer Learning with Partial Fine-Tuning (`model_4_mobilenetv2_ft`)

### Architecture
Cloned Model 3 architecture and trained weights into an independent instance (`model_4_mobilenetv2_ft`):
- **Selective Unfreezing:** Unfroze the top 30 layers of the `MobileNetV2` backbone (`UNFREEZE_FROM = -30` out of 154 layers), while keeping internal `BatchNormalization` layers frozen for training stability.
- **Classification Head:** Retained `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(4, softmax)`.
- **Parameters & Training Setup:** `2,263,108` total parameters (`1,515,844` trainable, `747,264` non-trainable). Trained with `Adam` (`lr=1e-5`), `sparse_categorical_crossentropy`, `validation_split=0.1`, `batch_size=32`, up to 10 epochs, and `EarlyStopping` (`monitor="val_loss"`, `patience=3`, `restore_best_weights=True`).

### Results

**Training Dynamics (Loss and Accuracy)**  
Training accuracy climbed overall from `74.49%` at Epoch 1 (`loss=0.6312`) to `90.28%` at Epoch 10 (`loss=0.2694`), while validation accuracy improved from `70.97%` to `75.00%`. Validation loss reached its minimum at Epoch 8 (`val_loss=0.6749`, `val_accuracy=74.44%`) before edging up slightly at Epochs 9–10 (`0.6782` and `0.6819`). All 10 epochs ran without triggering an early stop; `EarlyStopping` restored the best (Epoch 8) weights, limiting (but not eliminating) the overfitting shown by the widening train–validation gap and yielding a test loss of **0.6236** and a test accuracy of **75.64%** (`+4.58` percentage points over Model 3 and `+31.28` percentage points over Model 2).

| Loss Curve | Accuracy Curve |
| :---: | :---: |
| ![](model_4_loss.png) | ![](model_4_accuracy.png) |

**Confusion Matrix and Classification Report**

- **Recall.** Relative to Model 3, recall rose for `social_activities` (`54.63% → 71.66%`, `526/734`), `leisure_activities` (`62.47% → 66.38%`, `628/946`), and `work_activities` (`75.08% → 77.27%`, `741/959`), with a small decrease for `sport_activities` (`88.03% → 86.16%`, `828/961`).
- **Precision.** Precision rose for all four groups: `leisure_activities` (`66.26% → 74.58%`), `social_activities` (`67.74% → 69.12%`), `sport_activities` (`89.90% → 94.95%`), and `work_activities` (`61.28% → 65.87%`). It remains lowest for `work_activities`: of the `1,125` images predicted as this group, `741` were correct.
- **Main errors.** Fewer `social_activities` images were misclassified as `work_activities` (`175 → 125` samples, `23.84% → 17.03%`) or `leisure_activities` (`121 → 67` samples, `16.49% → 9.13%`). The largest remaining error is still `leisure_activities` predicted as `work_activities`, although it also decreased (`245 → 222` samples, `25.90% → 23.47%`). In contrast, slightly more images were misclassified as `social_activities`, both from `work_activities` (`68 → 92` samples, `7.09% → 9.59%`) and from `sport_activities` (`30 → 56` samples, `3.12% → 5.83%`).

<p align="center">
  <img src="model_4_cm.png" width="460" alt="Model 4 Confusion Matrix">
</p>

| True \ Pred | Leisure | Social | Sport | Work |
| --- | :---: | :---: | :---: | :---: |
| **Leisure** | 628 (66.38%) | 87 (9.20%) | 9 (0.95%) | 222 (23.47%) |
| **Social** | 67 (9.13%) | 526 (71.66%) | 16 (2.18%) | 125 (17.03%) |
| **Sport** | 40 (4.16%) | 56 (5.83%) | 828 (86.16%) | 37 (3.85%) |
| **Work** | 107 (11.16%) | 92 (9.59%) | 19 (1.98%) | 741 (77.27%) |

| Activity Group | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| `leisure_activities` | 74.58% | 66.38% | 70.25% | 946 |
| `social_activities` | 69.12% | 71.66% | 70.37% | 734 |
| `sport_activities` | 94.95% | 86.16% | 90.34% | 961 |
| `work_activities` | 65.87% | 77.27% | 71.11% | 959 |
| **Accuracy** | | | **75.64%** | 3,600 |
| **Macro avg** | 76.13% | 75.37% | 75.52% | 3,600 |
| **Weighted avg** | 76.59% | 75.64% | 75.87% | 3,600 |

### Key Takeaways
Partially fine-tuning the upper `MobileNetV2` layers at `lr=1e-5` delivered the strongest accuracy (`75.64%`), lowest test loss (`0.6236`), and per-class F1 scores of at least `70.25%` in every group, corresponding to a Macro F1 of `75.52%` and a Weighted F1 of `75.87%`, while requiring careful early stopping to contain upper-layer overfitting.

---

## Model Evaluation & Performance Benchmarking

| Model | Name / Approach | Trainable Params | Test Loss | Test Acc | Macro F1 | Weighted F1 |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Model 1** | `baseline_cnn` (3× Conv `valid`, `batch_size=64`, `lr=1e-3`) | 101,764 | 1.1304 | 49.75% | 48.86% | 49.53% |
| **Model 2** | `deeper_cnn_bn_dropout` (4× Conv `same` + BN + Dropout, `batch_size=32`, `lr=1e-3`) | 249,700 | 1.2228 | 44.36% | 44.01% | 44.64% |
| **Model 3** | `model_3_mobilenetv2_fe` (frozen backbone, `batch_size=32`, `lr=1e-3`) | 5,124 | 0.6996 | 71.06% | 70.31% | 70.95% |
| **Model 4** | `model_4_mobilenetv2_ft` (top 30 layers, `batch_size=32`, `lr=1e-5`) | 1,515,844 | 0.6236 | 75.64% | 75.52% | 75.87% |



### Cross-Model Summary Chart

<p align="center">
  <img src="models_comparison.png" width="550" alt="Cross-Model Comparison">
</p>
<p align="center"><em>Test Accuracy (%) and Macro F1 (%) across Models 1–4 on the held-out test set (N = 3,600). FE = feature extraction (frozen backbone); FT = fine-tuning (top 30 layers unfrozen).</em></p>

---

## Key Findings, Limitations & Future Work

- **From-Scratch Ceiling:** Models 1 and 2 remained below 50% test accuracy (underfitting in Model 1; sharp validation volatility up to `val_loss=2.6426` at Epoch 7 in Model 2).
- **Transfer Learning Gains:** A frozen, pretrained `MobileNetV2` backbone lifted accuracy to `71.06%`, and partial fine-tuning of the top 30 layers (`lr=1e-5`) reached `75.64%` (`test_loss=0.6236`, Macro F1 `75.52%`, Weighted F1 `75.87%`), with `EarlyStopping` mitigating late-epoch overfitting (`90.28%` train vs. `75.00%` val accuracy at Epoch 10).
- **Semantic Overlap:** Seated postures across `work_activities`, `leisure_activities`, and `social_activities` likely explain the residual spillover (`23.47%` and `17.03%` into `work_activities` in Model 4).
- **Future Directions:** Alternative backbones (`EfficientNet`, `ConvNeXt`), gradual unfreezing, data augmentation, richer object-detection or semantic-segmentation annotations, and overlap-aware tuning.
- **Deployment & Governance:** Not recommended as a standalone high-stakes or clinical system; viable only as a confidence-gated MVP with human review, opt-in consent, data minimization, anonymization, and access, retention, and audit rules.

---

## How to Run the Project

1. **Download `archive.zip`** from the [Kaggle HAR dataset](https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label) (not stored in GitHub due to file size limits). Do not extract it.
2. **Place `archive.zip` in the same folder** as `deep_learning_final_project.py`.
3. **Install the dependencies:**  
   `pip install tensorflow scikit-learn pandas numpy matplotlib pillow`
4. **Run the script from that folder:**  
   `python deep_learning_final_project.py`

The script runs the 4-group mapping, the stratified 80/20 split (`SEED = 42`), and the training of all four models, then prints the metrics and displays the plots. When running locally, close each plot window to continue.

**In Google Colab:** upload both files to `/content`, then run `%run deep_learning_final_project.py` in a cell. A GPU with High-RAM is recommended, since the image arrays alone take about 7 GB. Results may differ slightly between runs because GPU training is not fully deterministic.

---

## Author

**Kerem Bar**  
*Master's Student in Applied Data Science & AI Applications*  
*Department of Information Science & Artificial Intelligence Applications, Bar-Ilan University*