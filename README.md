# Human Activity Recognition from RGB Images: A Comparative Evaluation of CNN Architectures

An empirical Deep Learning research pipeline benchmarking four Convolutional Neural Network (CNN) architectures for four class Human Activity Recognition (HAR) from static RGB images (N = 18,000, [Kaggle HAR dataset](https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label)), progressing from from scratch CNNs to frozen and partially fine-tuned `MobileNetV2` transfer learning.

![](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)
![](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-CNN%20%26%20MobileNetV2-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![](https://img.shields.io/badge/Task-4--Class%20HAR-1B365D?style=flat)
![](https://img.shields.io/badge/Split-Stratified%2080%2F20%20(SEED%3D42)-2E7D32?style=flat)
![](https://img.shields.io/badge/Best%20Test%20Acc-75.64%25-44cc11?style=flat)
![](https://img.shields.io/badge/Project-Completed-44cc11?style=flat)

## Project Overview

Automated Human Activity Recognition (HAR) from static images supports behavioral analytics across social media and wellness workflows by characterizing daily routines and work and rest balance. This study formulates HAR as a four class supervised RGB image classification task over the [Kaggle HAR dataset](https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label) (N = 18,000 images across 15 original action category labels consolidated into `sport_activities`, `work_activities`, `leisure_activities`, and `social_activities`), comparing generalization, training stability, and deployment trade offs across four CNN configurations.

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

Source dataset: [Kaggle HAR Dataset with Label](https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label) (`archive.zip`). Because the raw archive is too large for GitHub, images and pre-saved CSV splits are not stored in the repository; the 15 original labels are consolidated into four target groups and split 80/20 stratified (`SEED = 42`: 14,400 train / 3,600 test) reproducibly during script execution. This exact same train and test split is held identical across all four evaluated models to ensure a controlled, leak-free comparison.

| Target Group | Merged Original Labels (15) | Train (80%) | Test (20%) | Total Share |
| --- | --- | :---: | :---: | :---: |
| `sport_activities` | `running`, `cycling`, `dancing`, `fighting` | 3,840 | 961 | 4,801 (26.7%) |
| `work_activities` | `using_laptop`, `sitting`, `texting`, `calling` | 3,836 | 959 | 4,795 (26.6%) |
| `leisure_activities` | `sleeping`, `eating`, `drinking`, `listening_to_music` | 3,787 | 946 | 4,733 (26.3%) |
| `social_activities` | `hugging`, `laughing`, `clapping` | 2,937 | 734 | 3,671 (20.4%) |
| **Total** | **All 15 Original Labels** | **14,400** | **3,600** | **18,000 (100.0%)** |

---

## Preprocessing & Scaling Isolation

- **Integrity Audit:** Across all 18,000 images, confirmed 0 corrupted files, consistent RGB color mode, and 606 unique resolutions (most frequent: (275, 183) with 4,344 images and (300, 168) with 1,446 images).
- **Leak-Free Partitioning:** Metadata from train and test splits was consolidated, mapped to the four target groups, and split 80/20 stratified on the 15 original labels prior to pixel level transformations. The exact same sample indices are used for every model.
- **Models 1–2 (`X_train_norm`, `X_test_norm`):** Verified RGB, resized to 128x128, cast to `float32`, normalized per channel to [0.0, 1.0] (division by 255.0), paired with `int64` targets `y_train` and `y_test`.
- **Models 3–4 (`X_train_m3`, `X_test_m3`):** Derived from raw scale via `MobileNetV2` `preprocess_input` to [-1.0, 1.0], keeping the [0, 1] arrays untouched for controlled comparison.

---

## Model-by-Model Findings & Visual Diagnostics

All four architectures were trained for up to 10 epochs with `Adam`, `sparse_categorical_crossentropy`, `validation_split=0.1`, and `EarlyStopping` (`monitor="val_loss"`, `patience=3`, `restore_best_weights=True`).

### Model 1: `baseline_cnn` (49.75% Test Acc, 1.1304 Loss)

- **Setup & Details:** From scratch CNN with 3 convolutional layers (`valid` padding), `batch_size=64`, `lr=1e-3`, 101,764 trainable parameters. Trained across all 10 epochs without triggering `EarlyStopping` (narrow train and validation accuracy gap of 1.53 percentage points at Epoch 10).
- **Conclusions:** Clear underfitting rather than overfitting: the network captures coarse motion cues on `sport_activities` (65.9% recall) and moderate `work_activities` (59.5%), but `leisure_activities` (31.2%) and `social_activities` (39.8%) spill heavily into `work_activities` (37.9% and 31.2%).
- **Goal for Next Model (Model 2):** Increase representational capacity and spatial retention (`same` padding, 4 conv blocks, `BatchNormalization`, `GlobalAveragePooling2D`, `batch_size=32`) to reduce underfitting.

| Confusion Matrix | Loss Curve | Accuracy Curve |
| :---: | :---: | :---: |
| ![](model_1_cm.png) | ![](model_1_loss.png) | ![](model_1_accuracy.png) |

| True \ Pred | Leisure | Social | Sport | Work |
| --- | --- | --- | --- | --- |
| **Leisure** | 295 (31.2%) | 222 (23.5%) | 70 (7.4%) | 359 (37.9%) |
| **Social** | 135 (18.4%) | 292 (39.8%) | 78 (10.6%) | 229 (31.2%) |
| **Sport** | 78 (8.1%) | 76 (7.9%) | 633 (65.9%) | 174 (18.1%) |
| **Work** | 132 (13.8%) | 175 (18.2%) | 81 (8.4%) | 571 (59.5%) |

### Model 2: `improved_same_conv4_bn_gap` (44.36% Test Acc, 1.2228 Loss)

- **Setup & Details:** 4 convolutional layers (`same` padding), `BatchNormalization`, `GlobalAveragePooling2D`, `batch_size=32`, `lr=1e-3`, 249,700 trainable parameters.
- **Conclusions:** Raised training accuracy to 52.37%, yet introduced sharp validation volatility (peaking at Epoch 5, spiking to `val_loss=2.6426` at Epoch 7, and halting at Epoch 8 with Epoch 5 weights restored). Mutual confusion across `leisure_activities`, `social_activities`, and `work_activities` lowered test accuracy below Model 1.
- **Goal for Next Model (Model 3):** Replace from scratch feature extraction with pretrained ImageNet representations (`MobileNetV2` frozen backbone) to overcome small-sample/high-variance training limits.

| Confusion Matrix | Loss Curve | Accuracy Curve |
| :---: | :---: | :---: |
| ![](model_2_cm.png) | ![](model_2_loss.png) | ![](model_2_accuracy.png) |

| True \ Pred | Leisure | Social | Sport | Work |
| --- | --- | --- | --- | --- |
| **Leisure** | 331 (35.0%) | 224 (23.7%) | 38 (4.0%) | 353 (37.3%) |
| **Social** | 229 (31.2%) | 231 (31.5%) | 48 (6.5%) | 226 (30.8%) |
| **Sport** | 274 (28.5%) | 16 (1.7%) | 432 (45.0%) | 239 (24.9%) |
| **Work** | 199 (20.8%) | 126 (13.1%) | 31 (3.2%) | 603 (62.9%) |

### Model 3: `model_3_mobilenetv2_fe` (71.06% Test Acc, 0.6996 Loss)

- **Setup & Details:** Frozen ImageNet `MobileNetV2` backbone (`training=False`, `batch_size=32`, `lr=1e-3`), 5,124 trainable classification-head parameters.
- **Conclusions:** Delivered a major generalization jump over from scratch CNNs. `EarlyStopping` halted at Epoch 9 and restored Epoch 6 weights (`val_loss=0.7470`, `val_accuracy=69.86%`), reducing spillover into `work_activities` to 25.9% (`leisure_activities`) and 23.8% (`social_activities`).
- **Goal for Next Model (Model 4):** Adapt high-level semantic filters to HAR nuances via controlled partial fine-tuning of the top 30 `MobileNetV2` layers with a low learning rate (`lr=1e-5`).

| Confusion Matrix | Loss Curve | Accuracy Curve |
| :---: | :---: | :---: |
| ![](model_3_cm.png) | ![](model_3_loss.png) | ![](model_3_accuracy.png) |

| True \ Pred | Leisure | Social | Sport | Work |
| --- | --- | --- | --- | --- |
| **Leisure** | 591 (62.5%) | 93 (9.8%) | 17 (1.8%) | 245 (25.9%) |
| **Social** | 121 (16.5%) | 401 (54.6%) | 37 (5.0%) | 175 (23.8%) |
| **Sport** | 50 (5.2%) | 30 (3.1%) | 846 (88.0%) | 35 (3.6%) |
| **Work** | 130 (13.6%) | 68 (7.1%) | 41 (4.3%) | 720 (75.1%) |

### Model 4: `model_4_mobilenetv2_ft` (75.64% Test Acc, 0.6236 Loss)

- **Setup & Details:** Cloned Model 3 and fine-tuned the top 30 `MobileNetV2` layers (`lr=1e-5`, `BatchNormalization` kept frozen), 1,515,844 trainable parameters.
- **Conclusions:** Achieved the strongest overall performance, balanced per class F1 scores (≥ 70.25%), Macro F1 of 75.52%, and Weighted F1 of 75.87%. Training accuracy rose to 90.28% by Epoch 10 against 75.00% validation accuracy, so `EarlyStopping` restored Epoch 8 weights (`val_loss=0.6749`) to contain upper layer overfitting.

| Confusion Matrix | Loss Curve | Accuracy Curve |
| :---: | :---: | :---: |
| ![](model_4_cm.png) | ![](model_4_loss.png) | ![](model_4_accuracy.png) |

| True \ Pred | Leisure | Social | Sport | Work |
| --- | --- | --- | --- | --- |
| **Leisure** | 628 (66.4%) | 87 (9.2%) | 9 (1.0%) | 222 (23.5%) |
| **Social** | 67 (9.1%) | 526 (71.7%) | 16 (2.2%) | 125 (17.0%) |
| **Sport** | 40 (4.2%) | 56 (5.8%) | 828 (86.2%) | 37 (3.9%) |
| **Work** | 107 (11.2%) | 92 (9.6%) | 19 (2.0%) | 741 (77.3%) |

---

## Model Evaluation & Performance Benchmarking

| Model | Name / Approach | Trainable Params | Test Loss | Test Acc | Macro F1 | Weighted F1 |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Model 1** | `baseline_cnn` (3x Conv `valid`, `batch_size=64`, `lr=1e-3`) | 101,764 | 1.1304 | 49.75% | 48.86% | 49.53% |
| **Model 2** | `improved_same_conv4_bn_gap` (4x Conv `same` + BN + GAP, `batch_size=32`, `lr=1e-3`) | 249,700 | 1.2228 | 44.36% | 44.00% | 44.64% |
| **Model 3** | `model_3_mobilenetv2_fe` (frozen backbone, `batch_size=32`, `lr=1e-3`) | 5,124 | 0.6996 | 71.06% | 70.31% | 70.95% |
| **Model 4** | `model_4_mobilenetv2_ft` (top 30 layers, `batch_size=32`, `lr=1e-5`) | 1,515,844 | 0.6236 | 75.64% | 75.52% | 75.87% |

### Per-Class Classification Report — Best Model (`model_4_mobilenetv2_ft`)

| Activity Group | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | :---: |
| `leisure_activities` | 74.58% | 66.38% | 70.25% | 946 |
| `social_activities` | 69.12% | 71.66% | 70.37% | 734 |
| `sport_activities` | 94.95% | 86.16% | 90.34% | 961 |
| `work_activities` | 65.87% | 77.27% | 71.11% | 959 |

### Cross-Model Summary Chart

| Cross-Model Comparison |
| :---: |
| ![](models_comparison.png) |
| *Test Accuracy (%) and Macro F1 (%) across Models 1–4 on the held-out test set (N = 3,600).* |

---

## Key Findings, Limitations & Future Work

- **From Scratch Ceiling:** Models 1 and 2 remained below 50% test accuracy (underfitting in Model 1; sharp validation volatility up to `val_loss=2.6426` at Epoch 7 in Model 2).
- **Transfer Learning Gains:** Freezing `MobileNetV2` lifted accuracy to 71.06%, and partial fine-tuning of the top 30 layers (`lr=1e-5`) reached 75.64% (`test_loss=0.6236`, Macro F1 75.52%, Weighted F1 75.87%), with `EarlyStopping` mitigating late epoch overfitting (90.28% train vs. 75.00% val accuracy at Epoch 10).
- **Semantic Overlap:** Seated postures across `work_activities`, `leisure_activities`, and `social_activities` likely explain the residual spillover (23.5% and 17.0% into `work_activities` in Model 4).
- **Future Directions:** Alternative backbones (`EfficientNet`, `ConvNeXt`), gradual unfreezing, data augmentation, richer object detection or semantic segmentation annotations, and overlap aware tuning.
- **Deployment & Governance:** Not recommended as a standalone high stakes or clinical system; viable only as a confidence gated MVP with human review, opt-in consent, data minimization, anonymization, and access, retention, and audit rules.

---

## How to Run the Project

1. **Download `archive.zip`** from the [Kaggle HAR dataset](https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label) (not stored in GitHub due to file size limits) and place it in your Google Drive or upload it when prompted in Colab.
2. **Run the Python script:**
   `deep_learning_final_project.py` (generates the 4-group mapping, stratified 80/20 split with `SEED = 42`, model training, metrics, and plots).

---

## Author

**Kerem Bar**

*Master's Student in Applied Data Science & AI Applications*

*Department of Information Science & Artificial Intelligence Applications, Bar-Ilan University*
