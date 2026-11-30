"""
========================================================================================
TRAINING PHASE: V1 — Baseline From-Scratch Convolutional Pose Network
========================================================================================

Model Architecture:
  - 4-layer shallow Convolutional Neural Network (CNN) built from scratch.
  - Zero pretrained weights (pure random initialization).
  - Encoder downsamples input image from 256x256 to 64x64 feature maps.
  - Final 1x1 Convolution outputs 16 spatial Gaussian heatmaps (64x64x16).

Dataset:
  - MPII Filtered Exercise Dataset (3,637 person crops).
  - Train Split: 2,909 images | Validation Split: 728 images.

VIVA EXPLANATION / KEY TAKEAWAYS:
  1. What was the goal?
     - Serve as the initial experimental baseline to test whether a simple CNN
       can learn 2D heatmap pose estimation from scratch without transfer learning.
  2. Why did it struggle (12.67% PCK@0.2 / 23.40% PCK@3px)?
     - Receptive Field Limitation: 4 shallow conv layers are insufficient to capture
       global body posture context.
     - Moving Extremities Failure: While Head Top reached ~25.7% accuracy, knee and ankle
       accuracy was < 5% due to high limb articulation and lack of semantic depth.
  3. Key Parameters:
     - Epochs: 50 | Batch Size: 16 | Optimizer: Adam (lr=1e-3) | Loss: Masked MSE
========================================================================================
"""

import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ----------------- 1. Configuration & Paths -----------------
PHASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE_DIR.parent.parent

# Dataset source paths
DATASET_DIR = PROJECT_ROOT / "datasets" / "MPII Dataset" / "filtered_exercise_dataset" / "person_training_dataset"
IMAGE_DIR = DATASET_DIR / "images"
HEATMAP_DIR = DATASET_DIR / "heatmaps"
ANNOTATIONS_FILE = DATASET_DIR / "annotations.json"
SPLIT_FILE = DATASET_DIR / "dataset_split.json"

# Output artifacts
BEST_MODEL_PATH = PHASE_DIR / "best_model.keras"
HISTORY_PATH = PHASE_DIR / "training_history.json"

INPUT_HEIGHT, INPUT_WIDTH = 256, 256
HEATMAP_SIZE = 64
NUM_JOINTS = 16
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 8


# ----------------- 2. Model Architecture (From Scratch) -----------------
def build_v1_scratch_model():
    """
    Shallow 4-block CNN encoder-decoder predicting 16 joint heatmaps.
    Input:  (256, 256, 3)
    Output: (64, 64, 16)
    """
    inputs = keras.Input((INPUT_HEIGHT, INPUT_WIDTH, 3), name="input_image")

    # Block 1: 256x256 -> 128x128
    x = layers.Conv2D(32, 3, strides=2, padding="same", name="conv1")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Block 2: 128x128 -> 64x64
    x = layers.Conv2D(64, 3, strides=2, padding="same", name="conv2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Block 3: Feature refinement at 64x64
    x = layers.Conv2D(128, 3, padding="same", name="conv3")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Block 4: Feature refinement at 64x64
    x = layers.Conv2D(128, 3, padding="same", name="conv4")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 1x1 Conv Head: 128 -> 16 Heatmap Channels
    outputs = layers.Conv2D(NUM_JOINTS, 1, padding="same", activation=None, name="joint_heatmaps")(x)
    return keras.Model(inputs, outputs, name="V1_Scratch_CNN_Pose")


# ----------------- 3. Masked Mean Squared Error Loss -----------------
def masked_mse(y_true, y_pred, joint_mask):
    """
    Computes MSE strictly over visible/annotated joints.
    joint_mask: (Batch, 16) where 1=valid/visible, 0=invisible/missing.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    joint_mask = tf.cast(joint_mask, tf.float32)

    # Per-joint MSE across spatial dimensions (64, 64)
    per_joint = tf.reduce_mean(tf.square(y_true - y_pred), axis=[1, 2])
    masked = per_joint * joint_mask
    visible_count = tf.reduce_sum(joint_mask)
    return tf.reduce_sum(masked) / tf.maximum(visible_count, 1.0)


# ----------------- 4. Dataset Loader -----------------
def load_sample(person_id, annotation_by_id):
    record = annotation_by_id[int(person_id)]
    image_name = record.get("image_name") or record.get("image") or f"person_{int(person_id):06d}.jpg"
    img_path = IMAGE_DIR / image_name
    hm_path = HEATMAP_DIR / (Path(image_name).stem + ".npz")

    img = keras.utils.load_img(img_path, target_size=(INPUT_HEIGHT, INPUT_WIDTH))
    img_arr = keras.utils.img_to_array(img) / 255.0

    with np.load(hm_path) as data:
        hm = data["heatmaps"].astype(np.float32)
        vis = data["visibility"].astype(np.int8)

    if hm.shape == (NUM_JOINTS, HEATMAP_SIZE, HEATMAP_SIZE):
        hm = np.transpose(hm, (1, 2, 0))

    joint_mask = (vis == 1).astype(np.float32)
    return img_arr, hm, joint_mask


def make_dataset(ids, annotation_by_id, is_training=True):
    def gen():
        for pid in ids:
            yield load_sample(pid, annotation_by_id)

    sig = (
        tf.TensorSpec(shape=(INPUT_HEIGHT, INPUT_WIDTH, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(HEATMAP_SIZE, HEATMAP_SIZE, NUM_JOINTS), dtype=tf.float32),
        tf.TensorSpec(shape=(NUM_JOINTS,), dtype=tf.float32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    if is_training:
        ds = ds.shuffle(buffer_size=256, reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ----------------- 5. Training Loop -----------------
def main():
    print("=" * 70)
    print("FITNESSVISION: V1 SCRATCH CNN POSE MODEL TRAINING")
    print("=" * 70)

    with open(SPLIT_FILE) as f:
        splits = json.load(f)
    with open(ANNOTATIONS_FILE) as f:
        ann = json.load(f)
    ann_by_id = {int(r.get("person_id", r.get("id"))): r for r in ann.get("annotations", ann)}

    train_ds = make_dataset(splits["train"], ann_by_id, is_training=True)
    val_ds = make_dataset(splits["validation"], ann_by_id, is_training=False)

    model = build_v1_scratch_model()
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.summary()

    @tf.function
    def train_step(images, heatmaps, masks):
        with tf.GradientTape() as tape:
            preds = model(images, training=True)
            loss = masked_mse(heatmaps, preds, masks)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss, tf.reduce_sum(masks)

    @tf.function
    def val_step(images, heatmaps, masks):
        preds = model(images, training=False)
        loss = masked_mse(heatmaps, preds, masks)
        return loss, tf.reduce_sum(masks)

    history = {"train_loss": [], "val_loss": []}
    best_loss = float("inf")

    print("\nStarting 50 Epochs Training...")
    for epoch in range(EPOCHS):
        t0 = time.time()
        t_loss, t_cnt = 0.0, 0.0
        for imgs, hms, msks in train_ds:
            l, c = train_step(imgs, hms, msks)
            t_loss += float(l.numpy()) * float(c.numpy())
            t_cnt += float(c.numpy())
        train_loss = t_loss / max(t_cnt, 1.0)

        v_loss, v_cnt = 0.0, 0.0
        for imgs, hms, msks in val_ds:
            l, c = val_step(imgs, hms, msks)
            v_loss += float(l.numpy()) * float(c.numpy())
            v_cnt += float(c.numpy())
        val_loss = v_loss / max(v_cnt, 1.0)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Time: {time.time()-t0:.1f}s")

        if val_loss < best_loss:
            best_loss = val_loss
            model.save(BEST_MODEL_PATH)
            print("  --> Best model checkpoint saved.")

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining Complete. Best Val Loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()
