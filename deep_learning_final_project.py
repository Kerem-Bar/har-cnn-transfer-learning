# -*- coding: utf-8 -*-
"""Human Activity Recognition from RGB Images
Kerem Bar | Deep Learning Final Project

Dataset (archive.zip): https://www.kaggle.com/datasets/wangboluo/harhuman-activity-recognition-dataset-with-label
Place archive.zip in the same folder as this script before running.

### Setup, Seeds, and Dataset Extraction
"""

import os
import random
import zipfile
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Fix random seeds for reproducibility across splits and weight initialization
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# Locate archive.zip uploaded to Google Drive (if running in Colab) or locally
local_zip_path = "/content/archive.zip"
relative_zip_path = "./archive.zip"
drive_zip_path = "/content/drive/MyDrive/archive.zip"
extract_path = "/content/har_dataset" if os.path.exists("/content") else "./har_dataset"

zip_path = None
if os.path.exists(local_zip_path):
    zip_path = local_zip_path
elif os.path.exists(relative_zip_path):
    zip_path = relative_zip_path
else:
    try:
        from google.colab import drive
        if not os.path.exists("/content/drive/MyDrive"):
            drive.mount("/content/drive", force_remount=False)
        if os.path.exists(drive_zip_path):
            zip_path = drive_zip_path
        else:
            zip_path = next(
                (os.path.join(root, "archive.zip")
                 for root, _, files in os.walk("/content/drive/MyDrive")
                 if "archive.zip" in files),
                None,
            )
    except Exception:
        zip_path = None

# Fallback: prompt direct upload in Colab only if archive.zip was not found above
if not zip_path or not os.path.exists(zip_path):
    try:
        from google.colab import files
        print("archive.zip not found in local paths or Drive. Please upload archive.zip:")
        uploaded = files.upload()
        if "archive.zip" in uploaded:
            zip_path = local_zip_path if os.path.exists(local_zip_path) else relative_zip_path
    except Exception:
        pass

if not zip_path or not os.path.exists(zip_path):
    raise FileNotFoundError("Dataset zip not found. Upload archive.zip to Google Drive or place it next to the script.")

os.makedirs(extract_path, exist_ok=True)
if not os.path.exists(os.path.join(extract_path, "Training_set.csv")):
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_path)

print("Extracted contents:", os.listdir(extract_path))

"""### Metadata Loading, 4-Class Grouping, and Stratified Split"""

base_dir = extract_path
train_csv = pd.read_csv(os.path.join(base_dir, "Training_set.csv"))
test_csv = pd.read_csv(os.path.join(base_dir, "Testing_set.csv"))

train_csv["source_split"] = "train"
test_csv["source_split"] = "test"
full_df = pd.concat([train_csv, test_csv], ignore_index=True)

image_lookup = {}
for split_name in ["train", "test"]:
    split_root = os.path.join(base_dir, split_name)
    for root, dirs, files in os.walk(split_root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                image_lookup[(split_name, f)] = os.path.join(root, f)
                if f not in image_lookup:
                    image_lookup[f] = os.path.join(root, f)

full_df["filepath"] = full_df.apply(
    lambda r: image_lookup.get((r["source_split"], r["filename"]), image_lookup.get(r["filename"])),
    axis=1,
)
full_df = full_df.dropna(subset=["filepath"]).reset_index(drop=True)

category_to_group = {
    "using_laptop": "work_activities",
    "sitting": "work_activities",
    "texting": "work_activities",
    "calling": "work_activities",
    "running": "sport_activities",
    "cycling": "sport_activities",
    "dancing": "sport_activities",
    "fighting": "sport_activities",
    "sleeping": "leisure_activities",
    "eating": "leisure_activities",
    "drinking": "leisure_activities",
    "listening_to_music": "leisure_activities",
    "hugging": "social_activities",
    "laughing": "social_activities",
    "clapping": "social_activities",
}
full_df["group"] = full_df["label"].map(category_to_group)
full_df = full_df[["filename", "label", "group", "filepath"]]

train_df, test_df = train_test_split(
    full_df,
    test_size=0.2,
    random_state=SEED,
    stratify=full_df["label"],
)

print("Train unique labels:", train_df["label"].nunique())
print("Test unique labels:", test_df["label"].nunique())

"""### Image Integrity Audit (Resolutions, Modes, Corruption Check)"""

sizes = Counter()
modes = Counter()
corrupted = []

for p in full_df["filepath"]:
    try:
        with Image.open(p) as img:
            sizes[img.size] += 1
            modes[img.mode] += 1
    except Exception as e:
        corrupted.append((p, str(e)))

print("Top 10 image sizes (width, height):", sizes.most_common(10))
print("Number of unique sizes:", len(sizes))
print("Image modes:", modes)
print("Corrupted files:", len(corrupted))

"""### Preprocessing Pipeline (RGB Resize, Normalization, Tensor Creation)"""

IMG_SIZE = (128, 128)
group_names = sorted(full_df["group"].unique())
label_to_idx = {name: idx for idx, name in enumerate(group_names)}
idx_to_label = {idx: name for name, idx in label_to_idx.items()}

def load_and_preprocess_images(df, img_size=IMG_SIZE):
    images = []
    targets = []
    for filepath, group in zip(df["filepath"], df["group"]):
        with Image.open(filepath) as img:
            img_rgb = img.convert("RGB")
            img_resized = img_rgb.resize(img_size)
            arr = np.asarray(img_resized, dtype=np.float32) / 255.0
        images.append(arr)
        targets.append(label_to_idx[group])
    X = np.stack(images, axis=0)
    y = np.array(targets, dtype=np.int64)
    return X, y

X_train_norm, y_train = load_and_preprocess_images(train_df, IMG_SIZE)
X_test_norm, y_test = load_and_preprocess_images(test_df, IMG_SIZE)

print("X_train_norm:", X_train_norm.shape, X_train_norm.dtype, X_train_norm.min(), X_train_norm.max())
print("X_test_norm:", X_test_norm.shape, X_test_norm.dtype, X_test_norm.min(), X_test_norm.max())

"""### Plotting Helpers (Curves & Confusion Matrix)"""

def show_curves(history_dict):
    epochs_range = range(1, len(history_dict["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(epochs_range, history_dict["loss"], marker="o", label="Train Loss")
    ax.plot(epochs_range, history_dict["val_loss"], marker="o", label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(list(epochs_range))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(epochs_range, history_dict["accuracy"], marker="o", label="Train Accuracy")
    ax.plot(epochs_range, history_dict["val_accuracy"], marker="o", label="Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(list(epochs_range))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    plt.close(fig)

def show_cm(y_true, y_pred, vmax=100):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    labels_clean = [g.replace("_activities", "").capitalize() for g in group_names]

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Recall (%)", rotation=270, labelpad=14)

    ax.set_xticks(np.arange(len(labels_clean)))
    ax.set_yticks(np.arange(len(labels_clean)))
    ax.set_xticklabels(labels_clean, rotation=20, ha="right")
    ax.set_yticklabels(labels_clean)
    ax.set_xlabel("Predicted label", labelpad=8)
    ax.set_ylabel("True label", labelpad=8)

    thresh = cm_pct.max() * 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_pct[i, j] > thresh else "#111827"
            ax.text(
                j, i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=9.5, fontweight="medium"
            )

    ax.set_xticks(np.arange(-0.5, len(labels_clean), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels_clean), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    plt.tight_layout()
    plt.show()
    plt.close(fig)

"""### Model 1: Baseline CNN (Training, Summary, Evaluation & Graphs)"""

NUM_CLASSES = 4
INPUT_SHAPE = X_train_norm.shape[1:]

tf.keras.utils.set_random_seed(SEED)
model_1 = keras.Sequential([
    layers.Input(shape=INPUT_SHAPE),
    layers.Conv2D(32, (3, 3), activation="relu", padding="valid"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu", padding="valid"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu", padding="valid"),
    layers.GlobalAveragePooling2D(),
    layers.Dense(64, activation="relu"),
    layers.Dense(NUM_CLASSES, activation="softmax"),
], name="baseline_cnn")

model_1.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_1 = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )
]

history_1 = model_1.fit(
    X_train_norm,
    y_train,
    validation_split=0.1,
    epochs=10,
    batch_size=64,
    callbacks=callbacks_1,
    verbose=1,
)

model_1.summary()
test_loss_1, test_acc_1 = model_1.evaluate(X_test_norm, y_test, verbose=0)
print(f"Model 1 (Baseline CNN) - Test loss: {test_loss_1:.4f}, Test accuracy: {test_acc_1:.4f}")

show_curves(history_1.history)
y_pred_probs_1 = model_1.predict(X_test_norm, verbose=0)
y_pred_1 = np.argmax(y_pred_probs_1, axis=1)
print(classification_report(y_test, y_pred_1, target_names=group_names, digits=4))
show_cm(y_test, y_pred_1, vmax=75)

"""### Model 2: Deeper Regularized CNN (BatchNorm + Dropout, Training, Evaluation & Graphs)"""

BATCH_SIZE_2 = 32

tf.keras.utils.set_random_seed(SEED)
model_2 = keras.Sequential([
    layers.Input(shape=INPUT_SHAPE),
    layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.Conv2D(128, (3, 3), padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(NUM_CLASSES, activation="softmax"),
], name="deeper_cnn_bn_dropout")

model_2.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_2 = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    ),
    keras.callbacks.ModelCheckpoint(
        filepath="model_2_best.weights.h5",
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
    ),
]

history_2 = model_2.fit(
    X_train_norm,
    y_train,
    validation_split=0.1,
    batch_size=BATCH_SIZE_2,
    epochs=10,
    callbacks=callbacks_2,
    verbose=1,
)

model_2.summary()
test_loss_2, test_acc_2 = model_2.evaluate(X_test_norm, y_test, batch_size=BATCH_SIZE_2, verbose=0)
print(f"Model 2 - Test loss: {test_loss_2:.4f}, Test accuracy: {test_acc_2:.4f}")

show_curves(history_2.history)
y_pred_probs_2 = model_2.predict(X_test_norm, batch_size=BATCH_SIZE_2, verbose=0)
y_pred_2 = np.argmax(y_pred_probs_2, axis=1)
print(classification_report(y_test, y_pred_2, target_names=group_names, digits=4))
show_cm(y_test, y_pred_2, vmax=75)

"""### Dedicated Normalization for Model 3 & 4 (MobileNetV2)"""

X_train_m3 = preprocess_input(X_train_norm * 255.0)
X_test_m3 = preprocess_input(X_test_norm * 255.0)

print("X_train_m3:", X_train_m3.shape, X_train_m3.dtype, X_train_m3.min(), X_train_m3.max())
print("X_test_m3 :", X_test_m3.shape, X_test_m3.dtype, X_test_m3.min(), X_test_m3.max())

"""### Model 3: MobileNetV2 Feature Extraction (Frozen Backbone)"""

BATCH_SIZE_3 = 32
EPOCHS_3 = 10

tf.keras.utils.set_random_seed(SEED)
backbone_m3 = MobileNetV2(
    input_shape=INPUT_SHAPE,
    include_top=False,
    weights="imagenet",
)
backbone_m3.trainable = False

inputs = keras.Input(shape=INPUT_SHAPE)
x = backbone_m3(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model_3 = keras.Model(inputs, outputs, name="model_3_mobilenetv2_fe")

model_3.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_m3 = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )
]

history_3 = model_3.fit(
    X_train_m3,
    y_train,
    validation_split=0.1,
    epochs=EPOCHS_3,
    batch_size=BATCH_SIZE_3,
    callbacks=callbacks_m3,
    verbose=1,
)

model_3.summary()
test_loss_3, test_acc_3 = model_3.evaluate(X_test_m3, y_test, batch_size=BATCH_SIZE_3, verbose=0)
print(f"Model 3 (MobileNetV2 FE) - Test loss: {test_loss_3:.4f}, Test acc: {test_acc_3:.4f}")

show_curves(history_3.history)
y_pred_probs_3 = model_3.predict(X_test_m3, batch_size=BATCH_SIZE_3, verbose=0)
y_pred_3 = np.argmax(y_pred_probs_3, axis=1)
print(classification_report(y_test, y_pred_3, target_names=group_names, digits=4))
show_cm(y_test, y_pred_3, vmax=100)

"""### Model 4: MobileNetV2 Partial Fine-Tuning (Clone, Train, Evaluation & Graphs)"""

FINE_TUNE_LR = 1e-5
UNFREEZE_FROM = -30
BATCH_SIZE_4 = 32
EPOCHS_4 = 10

tf.keras.utils.set_random_seed(SEED)
model_4 = keras.models.clone_model(model_3)
model_4.set_weights(model_3.get_weights())
model_4.name = "model_4_mobilenetv2_ft"

backbone_m4 = model_4.get_layer("mobilenetv2_1.00_128")
backbone_m4.trainable = True
for layer in backbone_m4.layers[:UNFREEZE_FROM]:
    layer.trainable = False
for layer in backbone_m4.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model_4.compile(
    optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_4 = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
]

history_4 = model_4.fit(
    X_train_m3,
    y_train,
    validation_split=0.1,
    epochs=EPOCHS_4,
    batch_size=BATCH_SIZE_4,
    callbacks=callbacks_4,
    verbose=1,
)

model_4.summary()
test_loss_4, test_acc_4 = model_4.evaluate(X_test_m3, y_test, batch_size=BATCH_SIZE_4, verbose=0)
print(f"Model 4 (MobileNetV2 FT) - Test loss: {test_loss_4:.4f}, Test acc: {test_acc_4:.4f}")

show_curves(history_4.history)
y_pred_probs_4 = model_4.predict(X_test_m3, batch_size=BATCH_SIZE_4, verbose=0)
y_pred_4 = np.argmax(y_pred_probs_4, axis=1)
print(classification_report(y_test, y_pred_4, target_names=group_names, digits=4))
show_cm(y_test, y_pred_4, vmax=100)

"""### 4 Models Comparison Chart"""

models = [
    "Model 1\n(Baseline)",
    "Model 2\n(BN+Dropout)",
    "Model 3\n(MobileNet FE)",
    "Model 4\n(MobileNet FT)",
]
# Scores from the final run reported in report.pdf (update them if you retrain)
test_acc = [49.75, 44.36, 71.06, 75.64]
macro_f1 = [48.86, 44.01, 70.31, 75.52]

x = np.arange(len(models))
width = 0.36

fig, ax = plt.subplots(figsize=(7.2, 4.0))
rects1 = ax.bar(x - width / 2, test_acc, width, label="Test Accuracy (%)")
rects2 = ax.bar(x + width / 2, macro_f1, width, label="Macro F1 (%)")

ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 92)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend()

for rect in rects1 + rects2:
    h = rect.get_height()
    ax.annotate(
        f"{h:.1f}%",
        xy=(rect.get_x() + rect.get_width() / 2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )

plt.tight_layout()
plt.show()
plt.close(fig)