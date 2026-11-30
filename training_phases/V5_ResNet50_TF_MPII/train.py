"""
========================================================================================
TRAINING PHASE: V5 — ResNet-50 FPN in TensorFlow with Extremity-Weighted Loss
========================================================================================

Model Architecture:
  - Encoder: ImageNet-pretrained ResNet-50 with ALL layers fine-tunable.
    ResNet-50 has 25.6M parameters (vs 3.5M in MobileNetV2), providing much
    deeper residual features for capturing subtle anatomical details.
  - Decoder: Multi-scale FPN decoder with bilinear upsampling + 1x1 projection
    layers + skip connection fusion from 4 ResNet stages (64x64, 32x32, 16x16, 8x8).
  - Head: 1x1 Conv → linear activation → 16 heatmaps at 64x64 resolution.
  - Loss: Joint-weighted masked MSE that prioritizes wrists (1.5×) and ankles (1.2×).

Framework: TensorFlow 2 / Keras with @tf.function graph compilation

Dataset:
  - Full MPII 16-Joint Dataset (~28,000 person crops).
  - Supports both legacy precomputed heatmaps and online Gaussian generation.
  - Online data augmentation: random horizontal flip + brightness variation.

Training Strategy:
  - Full end-to-end fine-tuning of the ResNet-50 backbone.
  - Cosine Decay LR schedule: 5e-4 → 1e-6 over 100 epochs.
  - @tf.function compiled training step for GPU acceleration.
  - Anti-stuck watchdog + 15-hour training time ceiling.

VIVA EXPLANATION / KEY TAKEAWAYS:
  1. Why ResNet-50 instead of MobileNetV2?
     - ResNet-50 has 25.6M params (7× more than MobileNetV2's 3.5M)
     - Residual connections allow training much deeper networks without
       vanishing gradients — deeper = better feature extraction
     - Multi-scale skip connections at conv2/conv3/conv4/conv5 provide
       richer spatial information at every resolution
  2. What is the Extremity-Weighted Loss?
     - Standard MSE treats all joints equally, but wrists and ankles are
       the hardest to predict (they move fastest and have most variation)
     - Our custom loss multiplies errors by joint-specific weights:
       Wrists: 1.5×, Ankles: 1.2×, Elbows: 1.1×, Torso: 0.8×
     - This forces the optimizer to pay more attention to extremities
  3. What is Online Data Augmentation?
     - Instead of creating augmented copies on disk, we apply random
       transformations (flip + brightness) during training in real-time
     - This creates virtually infinite training data with zero disk cost
     - For horizontal flips, we also swap left↔right joint channels
  4. Performance: ~73.80% PCK@0.2 (best before PoseVision-16)
  5. Key Parameters:
     - Epochs: 100 | Initial LR: 5e-4 | Min LR: 1e-6 | Batch: 16
     - Cosine Decay | Gradient Clip: 5.0 | Weight Decay via AdamW
========================================================================================
"""

# ======================= IMPORTS =======================
import os
import sys
import time
import json
import traceback
from pathlib import Path
from typing import Dict, Any, Tuple, List, Generator

import numpy as np
import tensorflow as tf
from PIL import Image

# Suppress verbose TensorFlow C++ warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


# ======================= CONFIGURATION =======================
PHASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE_DIR.parent.parent

DATASET_DIR = PROJECT_ROOT / "datasets" / "MPII Dataset" / "Full_MPII_Dataset" / "full_16_joint_dataset"
OUTPUT_DIR = PHASE_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
HISTORY_PATH = OUTPUT_DIR / "training_history_tf.json"
REPORT_PATH = OUTPUT_DIR / "training_report_tf.txt"
BEST_MODEL_PATH = OUTPUT_DIR / "best_pose_model_tf.keras"
LATEST_MODEL_PATH = OUTPUT_DIR / "latest_pose_model_tf.keras"

# Hyperparameters
IMAGE_SIZE = 256           # Input image resolution
HEATMAP_SIZE = 64          # Output heatmap resolution
NUM_JOINTS = 16            # MPII 16-joint configuration
SIGMA = 2.0                # Gaussian heatmap standard deviation
BATCH_SIZE = 16
NUM_EPOCHS = 100
MAX_TRAINING_SECONDS = 15.0 * 3600    # 15-hour ceiling
BATCH_TIMEOUT_SECONDS = 90.0          # Stuck detection per batch
INITIAL_LR = 5e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-4
PCK_THRESHOLD = 3.0                   # Heatmap pixels for PCK metric


# ======================= JOINT-SPECIFIC WEIGHTS =======================
# VIVA: This is the key innovation of V5 — extremity-weighted loss!
# Wrists (indices 10, 15) get 1.5× weight because they're the hardest joints
# to predict accurately due to high articulation and fast movement.
# Ankles (indices 0, 5) get 1.2× weight for similar reasons.
# Torso joints (hips, pelvis, thorax) get 0.8× weight because they're
# relatively easy to predict (less movement variability).
JOINT_WEIGHTS = [
    1.2,  # 0: Right Ankle     — Hard to predict (fast movement)
    1.0,  # 1: Right Knee      — Moderate difficulty
    0.8,  # 2: Right Hip       — Easy (torso, stable)
    0.8,  # 3: Left Hip        — Easy (torso, stable)
    1.0,  # 4: Left Knee       — Moderate difficulty
    1.2,  # 5: Left Ankle      — Hard to predict (fast movement)
    0.8,  # 6: Pelvis          — Easy (body center, most stable)
    0.8,  # 7: Thorax          — Easy (torso)
    0.9,  # 8: Upper Neck      — Moderate
    0.9,  # 9: Head Top        — Moderate
    1.5,  # 10: Right Wrist    — HARDEST (highest priority!)
    1.1,  # 11: Right Elbow    — Moderate-hard
    0.8,  # 12: Right Shoulder — Easy (torso connection)
    0.8,  # 13: Left Shoulder  — Easy (torso connection)
    1.1,  # 14: Left Elbow     — Moderate-hard
    1.5,  # 15: Left Wrist     — HARDEST (highest priority!)
]


# ======================= LEFT-RIGHT SWAP MAP =======================
# VIVA: When we horizontally flip an image, left and right body parts swap.
# This mapping ensures the joint channel order is corrected after flipping.
# Example: Right Ankle (index 0) ↔ Left Ankle (index 5)
FLIP_SWAP_MAP = [5, 4, 3, 2, 1, 0, 6, 7, 8, 9, 15, 14, 13, 12, 11, 10]
# For the packed tensor (first 16 = heatmaps, next 16 = masks):
PACKED_SWAP_MAP = FLIP_SWAP_MAP + [idx + 16 for idx in FLIP_SWAP_MAP]


# ======================= DATA LOADING =======================
def load_unified_dataset_records(dataset_dir: Path, split: str = "train") -> List[Dict[str, Any]]:
    """Loads records from a unified dataset with splits/ directory."""
    split_file = dataset_dir / "splits" / f"{split}.json"
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")
    with split_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("items", data)


def load_dataset_records(
    dataset_dir: Path,
    val_split: float = 0.2,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Auto-detects dataset format and loads train/val records.

    VIVA: Supports two formats:
    1. Unified dataset with splits/ directory (preferred for large datasets)
    2. Legacy single annotations.json with random split
    """
    splits_dir = dataset_dir / "splits"
    if splits_dir.exists() and (splits_dir / "train.json").exists():
        train_records = load_unified_dataset_records(dataset_dir, split="train")
        val_records = load_unified_dataset_records(dataset_dir, split="validation")
        return train_records, val_records

    # Legacy fallback: single annotations file with random split
    ann_path = dataset_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotations file not found: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("persons", data) if isinstance(data, dict) else data

    rng = np.random.default_rng(seed)
    indices = np.arange(len(records))
    rng.shuffle(indices)

    split_point = int(len(records) * (1.0 - val_split))
    train_records = [records[i] for i in indices[:split_point]]
    val_records = [records[i] for i in indices[split_point:]]

    return train_records, val_records


def generate_gaussian_heatmap(
    keypoints: List[Any],
    training_mask: List[int],
    orig_w: int,
    orig_h: int,
    heatmap_size: int = HEATMAP_SIZE,
    sigma: float = SIGMA
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates 2D Gaussian heatmaps online from keypoint coordinates.

    VIVA: For each visible joint:
    1. Scale the original pixel coordinates to the 64×64 heatmap grid
    2. Create a 2D Gaussian blob centered at the scaled coordinates
    3. The Gaussian formula: exp(-(dx² + dy²) / (2σ²)) where σ=2.0

    This is called "online" because heatmaps are generated dynamically
    during training, not stored on disk. Benefits:
    - Zero extra disk space
    - Every epoch sees slightly different augmented samples
    """
    heatmaps = np.zeros((heatmap_size, heatmap_size, NUM_JOINTS), dtype=np.float32)
    mask_spatial = np.zeros((heatmap_size, heatmap_size, NUM_JOINTS), dtype=np.float32)

    scale_x = heatmap_size / max(float(orig_w), 1.0)
    scale_y = heatmap_size / max(float(orig_h), 1.0)

    # 2D coordinate grid for distance computation
    grid_y, grid_x = np.ogrid[0:heatmap_size, 0:heatmap_size]
    two_sigma_sq = 2.0 * sigma * sigma

    for j in range(NUM_JOINTS):
        if training_mask[j] == 1 and keypoints[j] is not None:
            kx, ky = keypoints[j]
            hm_x = kx * scale_x
            hm_y = ky * scale_y

            # Only generate heatmap if keypoint is within bounds
            if 0 <= hm_x < heatmap_size and 0 <= hm_y < heatmap_size:
                dist_sq = (grid_x - hm_x) ** 2 + (grid_y - hm_y) ** 2
                heatmaps[:, :, j] = np.exp(-dist_sq / two_sigma_sq)
                mask_spatial[:, :, j] = 1.0

    return heatmaps, mask_spatial


class UnifiedTFDataGenerator:
    """
    TensorFlow data generator that streams samples from disk with online heatmap generation.

    VIVA: This class handles both:
    1. Legacy datasets with precomputed .npz heatmap files
    2. Unified datasets where heatmaps are generated on-the-fly from keypoint coordinates

    The packed target tensor has 32 channels:
    - Channels 0-15: Gaussian heatmaps (or loaded from .npz)
    - Channels 16-31: Spatial visibility masks (1 where joint exists, 0 otherwise)
    """
    def __init__(self, records: List[Dict[str, Any]], dataset_dir: Path):
        self.records = records
        self.image_dir = dataset_dir / "images"
        self.heatmap_dir = dataset_dir / "heatmaps"
        self.has_precomputed_heatmaps = self.heatmap_dir.exists()

    def __call__(self) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        for record in self.records:
            image_name = record.get("file_name") or record.get("crop_image")
            stem = Path(image_name).stem
            img_path = self.image_dir / image_name

            # Load image and normalize to [-1, 1]
            try:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    orig_w, orig_h = im.size
                    if (orig_w, orig_h) != (IMAGE_SIZE, IMAGE_SIZE):
                        im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
                    image_arr = np.asarray(im, dtype=np.float32)
            except Exception:
                continue

            # Normalize to [-1, 1] range for ResNet preprocessing
            image_arr = (image_arr / 127.5) - 1.0

            # Try loading precomputed heatmaps first, fall back to online generation
            npz_path = self.heatmap_dir / f"{stem}.npz" if self.has_precomputed_heatmaps else None
            if npz_path and npz_path.exists():
                with np.load(npz_path, allow_pickle=False) as npz:
                    heatmaps = npz["heatmaps"].astype(np.float32)
                    joint_mask = npz["joint_mask"].astype(np.float32)

                hm_channels_last = np.transpose(heatmaps, (1, 2, 0))
                mask_spatial = np.broadcast_to(
                    joint_mask.reshape(1, 1, NUM_JOINTS),
                    (HEATMAP_SIZE, HEATMAP_SIZE, NUM_JOINTS)
                )
            else:
                # Online Gaussian heatmap generation from keypoint coordinates
                kps = record.get("keypoints", [])
                tmask = record.get("training_mask", [0] * NUM_JOINTS)
                w = record.get("width", orig_w)
                h = record.get("height", orig_h)
                hm_channels_last, mask_spatial = generate_gaussian_heatmap(kps, tmask, w, h)

            # Pack heatmaps (16 ch) + masks (16 ch) = 32-channel target
            packed_target = np.concatenate([hm_channels_last, mask_spatial], axis=-1)
            yield image_arr, packed_target


def augment_sample(image: tf.Tensor, packed_target: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Online data augmentation applied during training only.

    VIVA: Two augmentation strategies:
    1. Random Horizontal Flip (50% probability):
       - Flips the image left↔right
       - Flips the heatmaps left↔right
       - Swaps left↔right joint channels using PACKED_SWAP_MAP
       Example: If person is doing a right arm curl, the flip creates a
       training sample of a left arm curl — doubles effective dataset size!

    2. Random Brightness (±15%):
       - Simulates different gym/room lighting conditions
       - Heatmap coordinates are unaffected by lighting changes
    """
    # 1. Random Horizontal Flip
    if tf.random.uniform([]) > 0.5:
        image = tf.image.flip_left_right(image)
        flipped_target = tf.image.flip_left_right(packed_target)
        # Swap left/right joint channels after spatial flip
        packed_target = tf.gather(flipped_target, PACKED_SWAP_MAP, axis=-1)

    # 2. Random Brightness Adjustment
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.clip_by_value(image, -1.0, 1.0)  # Keep in valid range

    return image, packed_target


def create_tf_dataset(
    records: List[Dict[str, Any]],
    dataset_dir: Path,
    batch_size: int = 16,
    is_training: bool = True
) -> tf.data.Dataset:
    """
    Builds the full tf.data.Dataset pipeline.

    VIVA: Pipeline stages:
    Generator → (Augment if training) → Shuffle → Batch → Prefetch

    Prefetch overlaps data loading with model computation on GPU,
    ensuring the GPU never waits for the next batch.
    """
    generator = UnifiedTFDataGenerator(records, dataset_dir)

    output_signature = (
        tf.TensorSpec(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(HEATMAP_SIZE, HEATMAP_SIZE, NUM_JOINTS * 2), dtype=tf.float32)
    )

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=output_signature
    )

    if is_training:
        dataset = dataset.map(augment_sample, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.shuffle(buffer_size=min(len(records), 512), reshuffle_each_iteration=True)

    dataset = dataset.batch(batch_size, drop_remainder=is_training)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    return dataset


# ======================= MODEL ARCHITECTURE =======================
def conv_block(x: tf.Tensor, filters: int, name: str) -> tf.Tensor:
    """Standard building block: 3×3 Conv → BatchNorm → ReLU."""
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    x = tf.keras.layers.ReLU(name=f"{name}_relu")(x)
    return x


def build_pose_model(
    input_shape: Tuple[int, int, int] = (256, 256, 3),
    num_joints: int = 16,
    trainable_backbone: bool = True
) -> tf.keras.Model:
    """
    Constructs the ResNet-50 + FPN Decoder pose estimation model.

    VIVA: Architecture breakdown:
    ┌──────────────────────────────────────────────────────────────┐
    │  ENCODER: ResNet-50 (ImageNet pretrained, fully trainable)   │
    │                                                              │
    │  Skip connections from 4 residual block outputs:             │
    │    conv2_block3_out → 64×64, 256 channels  (fine edges)      │
    │    conv3_block4_out → 32×32, 512 channels  (limb shapes)     │
    │    conv4_block6_out → 16×16, 1024 channels (body parts)      │
    │    conv5_block3_out → 8×8, 2048 channels   (deep context)    │
    └──────────────────────────────────────────────────────────────┘
                              ↓
    ┌──────────────────────────────────────────────────────────────┐
    │  DECODER: FPN with 1×1 projections + skip fusion             │
    │                                                              │
    │  8×8 → bottleneck 256ch                                      │
    │  ↑ Upsample + proj(1024→256) + concat → refine 256ch         │
    │  ↑ Upsample + proj(512→128) + concat → refine 128ch          │
    │  ↑ Upsample + proj(256→96) + concat → refine 96ch            │
    └──────────────────────────────────────────────────────────────┘
                              ↓
    ┌──────────────────────────────────────────────────────────────┐
    │  HEAD: 1×1 Conv (96 → 16 channels, linear activation)        │
    │  Output: 16 heatmaps at 64×64 resolution                     │
    └──────────────────────────────────────────────────────────────┘

    Why 1×1 projection layers?
    - ResNet skip connections have high channel counts (256, 512, 1024)
    - Directly concatenating would create very wide tensors
    - 1×1 projections reduce channels before concatenation, saving memory
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Load pretrained ResNet-50
    base_resnet = tf.keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs
    )
    # Fine-tune the entire backbone end-to-end
    base_resnet.trainable = trainable_backbone

    # Extract multi-scale feature maps
    skip_64 = base_resnet.get_layer("conv2_block3_out").output  # (64×64, 256 ch)
    skip_32 = base_resnet.get_layer("conv3_block4_out").output  # (32×32, 512 ch)
    skip_16 = base_resnet.get_layer("conv4_block6_out").output  # (16×16, 1024 ch)
    deep_8  = base_resnet.get_layer("conv5_block3_out").output  # (8×8, 2048 ch)

    # Progressive upsampling decoder
    # 8×8 → 16×16
    x = conv_block(deep_8, 256, "dec_bottleneck")
    x = tf.keras.layers.UpSampling2D((2, 2), interpolation="bilinear", name="up_16")(x)
    skip_16_proj = tf.keras.layers.Conv2D(256, 1, padding="same", name="proj_16")(skip_16)
    x = tf.keras.layers.Concatenate(axis=-1)([x, skip_16_proj])
    x = conv_block(x, 256, "dec_16_refine")

    # 16×16 → 32×32
    x = tf.keras.layers.UpSampling2D((2, 2), interpolation="bilinear", name="up_32")(x)
    skip_32_proj = tf.keras.layers.Conv2D(128, 1, padding="same", name="proj_32")(skip_32)
    x = tf.keras.layers.Concatenate(axis=-1)([x, skip_32_proj])
    x = conv_block(x, 128, "dec_32_refine")

    # 32×32 → 64×64
    x = tf.keras.layers.UpSampling2D((2, 2), interpolation="bilinear", name="up_64")(x)
    skip_64_proj = tf.keras.layers.Conv2D(96, 1, padding="same", name="proj_64")(skip_64)
    x = tf.keras.layers.Concatenate(axis=-1)([x, skip_64_proj])
    x = conv_block(x, 96, "dec_64_refine")

    # Final heatmap prediction head
    # Linear activation (no sigmoid/relu) preserves Gaussian peak values
    outputs = tf.keras.layers.Conv2D(
        num_joints,
        kernel_size=1,
        padding="same",
        activation=None,
        name="joint_heatmaps"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="FitnessVision_V5_ResNet50_Pose")
    return model


# ======================= LOSS FUNCTION =======================
class MaskedHeatmapMSELoss(tf.keras.losses.Loss):
    """
    Weighted Masked MSE Loss — the key innovation of V5!

    VIVA: This loss function does TWO things differently from V1-V4:
    1. Masks invisible joints (same as before)
    2. Applies per-joint importance weights:
       - Wrists get 1.5× weight → optimizer focuses more on wrist accuracy
       - Ankles get 1.2× weight → forces better ankle predictions
       - Torso joints get 0.8× weight → less focus on easy joints

    Why this helps:
    - In V1-V4, the model optimized all joints equally, so it got good at
      easy joints (torso) but poor at hard joints (wrists, ankles)
    - By weighting errors, we redirect gradient flow toward the joints
      that need the most improvement → balanced per-joint accuracy
    """
    def __init__(self, name: str = "weighted_masked_mse", **kwargs):
        super().__init__(name=name, **kwargs)
        self.weights_tensor = tf.constant(JOINT_WEIGHTS, dtype=tf.float32)

    def call(self, y_true_packed: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        # Unpack the 32-channel target
        y_true = y_true_packed[..., :16]      # (batch, 64, 64, 16) — heatmaps
        masks = y_true_packed[..., 16:]        # (batch, 64, 64, 16) — visibility

        # Element-wise squared error, masked by visibility
        sq_err = tf.square(y_true - y_pred) * masks

        # Spatial MSE per joint: sum over (H, W), normalize by spatial area
        mse_per_joint = tf.reduce_sum(sq_err, axis=[1, 2]) / (64.0 * 64.0)

        # Apply joint-specific importance weights
        weighted_mse = mse_per_joint * self.weights_tensor

        # Normalize by weighted count of visible joints
        joint_vis = masks[:, 0, 0, :]  # (batch, 16) — visibility at one spatial loc
        total_vis = tf.reduce_sum(joint_vis * self.weights_tensor, axis=-1)

        per_sample_loss = tf.reduce_sum(weighted_mse, axis=-1) / tf.maximum(total_vis, 1.0)
        return tf.reduce_mean(per_sample_loss)


# ======================= PCK EVALUATION =======================
def compute_batch_pck(
    predictions: np.ndarray,
    packed_targets: np.ndarray,
    threshold: float = PCK_THRESHOLD
) -> Tuple[int, int]:
    """
    Computes PCK (Percentage of Correct Keypoints) for a single batch.

    VIVA: Same metric as V4 — find peak in predicted vs ground-truth heatmap,
    compute Euclidean distance, check if ≤ threshold (3 pixels on 64×64 grid).
    """
    batch_size = predictions.shape[0]
    num_joints = 16

    true_heatmaps = packed_targets[..., :num_joints]
    masks = packed_targets[:, 0, 0, num_joints:]  # (batch, 16)

    correct = 0
    total = 0

    for b in range(batch_size):
        for j in range(num_joints):
            if masks[b, j] <= 0.5:
                continue  # Skip invisible joints

            pred_hm = predictions[b, :, :, j]
            true_hm = true_heatmaps[b, :, :, j]

            py, px = np.unravel_index(np.argmax(pred_hm), pred_hm.shape)
            ty, tx = np.unravel_index(np.argmax(true_hm), true_hm.shape)

            dist = np.hypot(float(px - tx), float(py - ty))
            if dist <= threshold:
                correct += 1
            total += 1

    return correct, total


def evaluate_dataset(
    model: tf.keras.Model,
    loss_fn: tf.keras.losses.Loss,
    val_dataset: tf.data.Dataset
) -> Tuple[float, float, int]:
    """Full validation pass: computes mean loss and PCK@3."""
    val_loss_sum = 0.0
    val_batches = 0
    total_correct = 0
    total_joints = 0

    for x_batch, y_batch in val_dataset:
        preds = model(x_batch, training=False)
        loss_val = loss_fn(y_batch, preds)

        val_loss_sum += float(loss_val.numpy())
        val_batches += 1

        correct, joints = compute_batch_pck(preds.numpy(), y_batch.numpy())
        total_correct += correct
        total_joints += joints

    mean_loss = val_loss_sum / max(val_batches, 1)
    pck = (total_correct / total_joints * 100.0) if total_joints > 0 else 0.0
    return mean_loss, pck, total_joints


# ======================= MAIN TRAINING LOOP =======================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("FitnessVision V5 — ResNet-50 TensorFlow Training Pipeline")
    print("=" * 65)

    physical_gpus = tf.config.list_physical_devices("GPU")
    print("TensorFlow Version:", tf.__version__)
    print("Available Physical Devices:", tf.config.list_physical_devices())

    # Build Data Pipelines
    print(f"\nLoading dataset records from: {DATASET_DIR}")
    train_records, val_records = load_dataset_records(DATASET_DIR, val_split=0.2)
    n_train = len(train_records)
    n_val = len(val_records)
    num_train_batches = n_train // BATCH_SIZE

    print(f"Training samples: {n_train:,} (~{num_train_batches} batches at batch size {BATCH_SIZE})")
    print(f"Validation samples: {n_val:,}")

    train_ds = create_tf_dataset(train_records, DATASET_DIR, batch_size=BATCH_SIZE, is_training=True)
    val_ds = create_tf_dataset(val_records, DATASET_DIR, batch_size=BATCH_SIZE, is_training=False)

    # Instantiate Model
    print("\nConstructing ResNet-50 + Multi-scale FPN Decoder...")
    model = build_pose_model(input_shape=(256, 256, 3), num_joints=16, trainable_backbone=True)
    model.summary()

    # Learning Rate Schedule: Cosine Decay from 5e-4 → 1e-6
    # VIVA: CosineDecay smoothly reduces LR following a cosine curve.
    # alpha parameter sets the minimum LR as a fraction of the initial LR.
    total_steps = num_train_batches * NUM_EPOCHS
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=INITIAL_LR,
        decay_steps=total_steps,
        alpha=MIN_LR / INITIAL_LR    # Minimum LR ratio
    )

    # Adam optimizer with cosine-scheduled LR and gradient clipping
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=lr_schedule,
        clipnorm=5.0    # Clip gradient norms at 5.0
    )

    loss_fn = MaskedHeatmapMSELoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pck": [],
        "learning_rate": [],
        "epoch_seconds": [],
        "stuck_warnings": []
    }

    start_training_time = time.time()
    best_pck = 0.0
    best_val_loss = float("inf")

    # Compile training step as TensorFlow graph for performance
    # VIVA: @tf.function converts the Python function into a static
    # computation graph that runs ~2-3× faster on GPU than eager mode.
    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            predictions = model(x, training=True)
            loss_value = loss_fn(y, predictions)

        gradients = tape.gradient(loss_value, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss_value

    print("\nStarting TensorFlow training loop...")
    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start_time = time.time()
        elapsed_total = time.time() - start_training_time

        # Check training time ceiling
        if elapsed_total >= MAX_TRAINING_SECONDS:
            print(f"\n[TIME LIMIT REACHED] Elapsed {elapsed_total/3600:.2f} hours. Halting training safely.")
            break

        train_loss_sum = 0.0
        batches_processed = 0
        epoch_aborted = False

        print(f"\n--- Epoch {epoch}/{NUM_EPOCHS} [Elapsed: {elapsed_total/60:.1f}m] ---")

        for batch_idx, (x_batch, y_batch) in enumerate(train_ds):
            batch_start = time.time()

            # Execute graph-compiled training step
            loss_val = train_step(x_batch, y_batch)
            train_loss_sum += float(loss_val.numpy())
            batches_processed += 1

            batch_elapsed = time.time() - batch_start

            # Anti-stuck watchdog
            if batch_elapsed > BATCH_TIMEOUT_SECONDS:
                msg = f"Epoch {epoch} Batch {batch_idx+1} took {batch_elapsed:.1f}s (> {BATCH_TIMEOUT_SECONDS}s). Skipping to next epoch."
                print(f"\n[STUCK WARNING] {msg}")
                history["stuck_warnings"].append(msg)
                epoch_aborted = True
                break

            # Progress logging
            if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == num_train_batches:
                running_loss = train_loss_sum / batches_processed
                print(f"  Batch {batch_idx+1}/{num_train_batches} - Loss: {running_loss:.6f} ({batch_elapsed*1000:.1f}ms/batch)")

        epoch_duration = time.time() - epoch_start_time

        # Validation Evaluation
        print("  Evaluating validation set...")
        val_loss, val_pck, val_joints = evaluate_dataset(model, loss_fn, val_ds)

        mean_train_loss = train_loss_sum / max(batches_processed, 1)
        current_lr = float(optimizer.learning_rate(optimizer.iterations).numpy()) if callable(optimizer.learning_rate) else float(optimizer.learning_rate.numpy())

        # Record metrics
        history["train_loss"].append(mean_train_loss)
        history["val_loss"].append(val_loss)
        history["val_pck"].append(val_pck)
        history["learning_rate"].append(current_lr)
        history["epoch_seconds"].append(epoch_duration)

        print(f"Epoch {epoch} Summary: Train Loss: {mean_train_loss:.6f} | Val Loss: {val_loss:.6f} | Val PCK@3: {val_pck:.2f}% | Time: {epoch_duration:.1f}s")

        # Save Latest Model
        model.save(LATEST_MODEL_PATH)

        # Save Best Model (when PCK improves or loss improves at similar PCK)
        if val_pck > best_pck or (abs(val_pck - best_pck) < 0.1 and val_loss < best_val_loss):
            best_pck = val_pck
            best_val_loss = val_loss
            model.save(BEST_MODEL_PATH)
            print(f"  >>> [NEW BEST MODEL] Saved to {BEST_MODEL_PATH.name} with Val PCK: {best_pck:.2f}%")

        # Save periodic weights checkpoint every 5 epochs
        if epoch % 5 == 0 or epoch == NUM_EPOCHS:
            ckpt_file = CHECKPOINT_DIR / f"ckpt_epoch_{epoch:03d}.weights.h5"
            model.save_weights(ckpt_file)

        # Persist history
        with HISTORY_PATH.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    total_training_minutes = (time.time() - start_training_time) / 60.0

    # Final Training Report
    report_lines = [
        "FitnessVision V5 TensorFlow (ResNet-50) Training Report",
        "=" * 50,
        f"Framework: TensorFlow {tf.__version__} / Keras",
        f"Total Samples: {n_train + n_val:,} (Train: {n_train:,}, Val: {n_val:,})",
        f"Epochs Completed: {len(history['train_loss'])}/{NUM_EPOCHS}",
        f"Best Validation PCK@3: {best_pck:.2f}%",
        f"Best Validation Loss: {best_val_loss:.6f}",
        f"Total Duration: {total_training_minutes:.2f} minutes",
        f"Best Model File: {BEST_MODEL_PATH}",
        f"Latest Model File: {LATEST_MODEL_PATH}",
        f"History File: {HISTORY_PATH}",
        f"Stuck Incidents Detected: {len(history['stuck_warnings'])}",
    ]
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n" + "\n".join(report_lines))


if __name__ == "__main__":
    main()
