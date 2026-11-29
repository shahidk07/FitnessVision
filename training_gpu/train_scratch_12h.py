"""
FitnessVision - From-Scratch 16-Joint Pose Estimation Training (12-Hour Limit)
=============================================================================
Trains a custom 10+ layer Convolutional + Deconvolutional Pose Network
completely from scratch (no pretrained weights) on Unified_Pose_Dataset (115k crops)
using this laptop's GPU (DirectML) with a strict 12-hour time limit.
"""

import json
import time
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

from datasets_tf import load_dataset_records, create_tf_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "Unified_Pose_Dataset"
OUTPUT_DIR = PROJECT_ROOT / "training_outputs" / "scratch_12h"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
HEATMAP_SIZE = 64
NUM_JOINTS = 16
BATCH_SIZE = 32
MAX_EPOCHS = 100
TIME_LIMIT_SECONDS = 12 * 3600  # 12 hours


def joint_masked_mse_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Computes MSE only over visible/annotated joints."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    gt_hm = y_true[:, :, :, :NUM_JOINTS]
    mask = y_true[:, :, :, NUM_JOINTS:]
    sq_err = tf.square(y_pred - gt_hm) * mask
    return tf.reduce_sum(sq_err) / tf.maximum(tf.reduce_sum(mask), 1.0)


def conv_block(x: tf.Tensor, filters: int, kernel_size: int = 3, strides: int = 1) -> tf.Tensor:
    x = layers.Conv2D(filters, kernel_size, strides=strides, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def build_scratch_pose_model() -> tf.keras.Model:
    """
    Custom from-scratch encoder-decoder pose network (15+ Conv/Deconv layers):
    256x256x3 -> 128 -> 64 -> 32 -> 16 -> 8 (encoder) -> 16 -> 32 -> 64x64x16 (decoder).
    """
    inputs = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="image_input")

    # Stage 1: 256 -> 128
    x = conv_block(inputs, 32, kernel_size=3, strides=2)
    x = conv_block(x, 32, kernel_size=3, strides=1)

    # Stage 2: 128 -> 64
    x = conv_block(x, 64, kernel_size=3, strides=2)
    x = conv_block(x, 64, kernel_size=3, strides=1)

    # Stage 3: 64 -> 32
    x = conv_block(x, 128, kernel_size=3, strides=2)
    x = conv_block(x, 128, kernel_size=3, strides=1)

    # Stage 4: 32 -> 16
    x = conv_block(x, 256, kernel_size=3, strides=2)
    x = conv_block(x, 256, kernel_size=3, strides=1)

    # Stage 5 (Bottleneck): 16 -> 8
    x = conv_block(x, 512, kernel_size=3, strides=2)
    x = conv_block(x, 512, kernel_size=3, strides=1)

    # Decoder: 8 -> 16 -> 32 -> 64
    for filters in (256, 128, 64):
        x = layers.Conv2DTranspose(filters, kernel_size=4, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

    x = layers.Dropout(0.1)(x)
    outputs = layers.Conv2D(NUM_JOINTS, kernel_size=1, padding="same", dtype="float32", name="heatmaps")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="FitnessVision_Scratch_16J")


class TimeLimitCallback(callbacks.Callback):
    """Stops training cleanly once elapsed wall-clock time exceeds max_seconds."""

    def __init__(self, max_seconds: float):
        super().__init__()
        self.max_seconds = max_seconds
        self.start_time = None

    def on_train_begin(self, logs=None):
        self.start_time = time.time()

    def on_batch_end(self, batch, logs=None):
        if self.start_time is not None and (time.time() - self.start_time) >= self.max_seconds:
            print(f"\n[TimeLimitCallback] 12-hour limit ({self.max_seconds}s) reached. Stopping training cleanly.")
            self.model.stop_training = True

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.time() - self.start_time
        remaining = max(0.0, self.max_seconds - elapsed)
        print(f"  [Timer] Elapsed: {elapsed / 3600:.2f}h | Remaining: {remaining / 3600:.2f}h")
        if elapsed >= self.max_seconds:
            print(f"\n[TimeLimitCallback] 12-hour limit reached at end of epoch {epoch + 1}. Stopping.")
            self.model.stop_training = True


def main():
    print("=" * 70)
    print("FitnessVision - From-Scratch 16-Joint Pose Training (12-Hour Limit)")
    print("=" * 70)
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    train_records, val_records = load_dataset_records(DATASET_DIR)
    print(f"Dataset loaded -> Train: {len(train_records):,}, Val: {len(val_records):,}")

    train_ds = create_tf_dataset(train_records, DATASET_DIR, batch_size=BATCH_SIZE, is_training=True)
    val_ds = create_tf_dataset(val_records, DATASET_DIR, batch_size=BATCH_SIZE, is_training=False)

    model = build_scratch_pose_model()
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss=joint_masked_mse_loss,
    )
    print(f"Model compiled: {model.name} | Total layers: {len(model.layers)} | Params: {model.count_params():,}")

    cb_list = [
        TimeLimitCallback(max_seconds=TIME_LIMIT_SECONDS),
        callbacks.ModelCheckpoint(
            filepath=str(OUTPUT_DIR / "best_scratch_16j.keras"),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            min_delta=1e-5,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.CSVLogger(str(OUTPUT_DIR / "epoch_log.csv")),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        callbacks=cb_list,
        verbose=1,
    )

    model.save(OUTPUT_DIR / "final_scratch_16j.keras")
    with (OUTPUT_DIR / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    print("Training finished! Outputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
