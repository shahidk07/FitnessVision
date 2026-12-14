"""
========================================================================================
TRAINING PHASE: V2 — Frozen MobileNetV2 Backbone on Full MPII Dataset
========================================================================================

Model Architecture:
  - Encoder: ImageNet-pretrained MobileNetV2 with ALL backbone layers FROZEN.
  - Decoder: Lightweight multi-scale FPN decoder with bilinear upsampling + skip
    connections from 3 MobileNetV2 intermediate layers (64x64, 32x32, 16x16).
  - Head: 1x1 Conv → sigmoid activation → 16 heatmaps at 64x64 resolution.

Dataset:
  - Full MPII Human Pose Dataset (~28,000 person crops).
  - Train/Validation split stored in separate folders.

Training Strategy:
  - Transfer Learning Phase 1: The MobileNetV2 backbone is completely frozen
    (backbone.trainable = False). Only the decoder head (~2M parameters) is trained.
  - This prevents catastrophic forgetting of ImageNet features while learning
    to decode body joint locations from the frozen feature maps.
  - Conservative batch size (4) to fit within 8 GB VRAM on RTX 2050 laptop.

VIVA EXPLANATION / KEY TAKEAWAYS:
  1. Why freeze the backbone?
     - MobileNetV2 was pretrained on ImageNet (1.4M images, 1000 classes).
     - Its convolutional filters already understand edges, textures, body parts.
     - By freezing it, we avoid destroying these useful features with random
       gradients from our small dataset. Only the decoder learns to convert
       MobileNetV2 features into heatmap predictions.
  2. What is the decoder doing?
     - The decoder progressively upsamples the 8x8 bottleneck features back to
       64x64 resolution using skip connections from 3 intermediate MobileNetV2
       layers. This is similar to U-Net architecture.
  3. Why did it achieve only ~19.80% PCK@0.2?
     - The frozen backbone cannot adapt its feature extraction to the specific
       domain of exercise pose estimation. It outputs generic ImageNet features
       that may not capture fine-grained joint locations well.
     - This motivates V3 (fine-tuning) where we unfreeze the backbone.
  4. Key Parameters:
     - Epochs: 30 | Batch Size: 4 | Optimizer: Adam (lr=1e-4)
     - Loss: Visibility-masked MSE (ignores invisible joints)
     - Callbacks: EarlyStopping (patience=6), ReduceLROnPlateau (factor=0.5)
========================================================================================
"""

# ======================= IMPORTS =======================
# Standard library modules for file I/O, timing, and error handling
from pathlib import Path
import json
import os
import time
import traceback

# Scientific computing
import numpy as np

# TensorFlow / Keras deep learning framework
import tensorflow as tf
from PIL import Image  # PIL is used to load and resize images

# ======================= CONFIGURATION =======================
# Directory setup: resolve paths relative to this script's location
PHASE_DIR = Path(__file__).resolve().parent          # training_phases/V2_.../
PROJECT_ROOT = PHASE_DIR.parent.parent               # FitnessVision/

# Dataset paths — Full MPII Dataset with separate train/validation folders
DATA_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "MPII Dataset"
    / "Full_MPII_Dataset"
    / "train_validation_dataset"
)

# Output directory for model artifacts
OUTPUT_DIR = PHASE_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
REPORT_PATH = OUTPUT_DIR / "training_report.txt"
HISTORY_PATH = OUTPUT_DIR / "training_history.json"
MODEL_PATH = OUTPUT_DIR / "fitnessvision_pose_v2.keras"

# Hyperparameters — conservative settings for 8 GB RAM / RTX 2050 laptop
IMAGE_SIZE = 256       # Input image resolution (256x256 pixels)
HEATMAP_SIZE = 64      # Output heatmap resolution (64x64 pixels per joint)
NUM_JOINTS = 16        # MPII defines 16 body keypoints
BATCH_SIZE = 4         # Small batch to fit in limited GPU memory
EPOCHS = 30            # Maximum training epochs (EarlyStopping may stop earlier)
LEARNING_RATE = 1e-4   # Adam optimizer learning rate
SEED = 42              # Random seed for reproducibility

# Suppress verbose TensorFlow C++ logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
tf.keras.utils.set_random_seed(SEED)


# ======================= DATA LOADING =======================
def load_records(split):
    """
    Loads annotation records from the JSON file for a given split ('train' or 'validation').
    Each record contains the image filename, joint coordinates, and visibility masks.

    VIVA: This function reads the annotation file that maps each person crop image
    to its 16 ground-truth joint positions and visibility flags.
    """
    annotation_path = DATA_ROOT / split / "annotations.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Missing annotations: {annotation_path}")
    with annotation_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    # Handle both formats: {"persons": [...]} or just [...]
    records = data.get("persons") if isinstance(data, dict) else data
    if not isinstance(records, list) or not records:
        raise ValueError(f"No person records found in {annotation_path}")
    return records


class PoseSequence(tf.keras.utils.Sequence):
    """
    Custom Keras data generator that loads batches lazily from disk.

    VIVA: Instead of loading the entire dataset into RAM (which would exceed memory
    on an 8 GB laptop), this generator loads one batch at a time. Each call to
    __getitem__ reads BATCH_SIZE images and their corresponding heatmaps from disk.

    The target tensor is packed as (64, 64, 32):
      - Channels 0-15: Ground-truth Gaussian heatmaps for each of the 16 joints
      - Channels 16-31: Binary visibility masks (1 = joint is visible, 0 = not)
    This packing allows the loss function to access both heatmaps and masks from
    a single tensor, which is required by Keras's model.fit() API.
    """

    def __init__(self, records, split, batch_size=BATCH_SIZE, shuffle=False):
        super().__init__()
        self.records = records
        self.split = split
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.image_dir = DATA_ROOT / split / "images"
        self.heatmap_dir = DATA_ROOT / split / "heatmaps"
        self.indices = np.arange(len(records))
        self.rng = np.random.default_rng(SEED)
        self.on_epoch_end()

    def __len__(self):
        """Returns the number of batches per epoch."""
        return (len(self.records) + self.batch_size - 1) // self.batch_size

    def on_epoch_end(self):
        """Shuffles indices at the end of each epoch for training randomness."""
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __getitem__(self, batch_index):
        """
        Loads and returns one batch of (images, packed_targets).

        VIVA: For each sample in the batch:
        1. Load the RGB image and resize to 256x256
        2. Normalize pixel values to [-1, 1] (MobileNetV2 expects this range)
        3. Load precomputed Gaussian heatmaps from .npz files
        4. Pack heatmaps (16 ch) and visibility masks (16 ch) into 32-channel target
        """
        batch_ids = self.indices[
            batch_index * self.batch_size:(batch_index + 1) * self.batch_size
        ]
        batch_records = [self.records[i] for i in batch_ids]

        # Pre-allocate numpy arrays for the batch
        images = np.empty((len(batch_records), IMAGE_SIZE, IMAGE_SIZE, 3), np.float32)
        targets = np.empty(
            (len(batch_records), HEATMAP_SIZE, HEATMAP_SIZE, NUM_JOINTS * 2),
            np.float32
        )

        for i, record in enumerate(batch_records):
            image_name = record["crop_image"]
            image_path = self.image_dir / image_name
            heatmap_path = self.heatmap_dir / (Path(image_name).stem + ".npz")

            # Load and resize the image using PIL
            with Image.open(image_path) as im:
                im = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
                image = np.asarray(im, dtype=np.float32)

            # Load precomputed heatmaps and joint visibility mask from .npz archive
            with np.load(heatmap_path, allow_pickle=False) as archive:
                heatmaps = archive["heatmaps"].astype(np.float32)   # (16, 64, 64)
                mask = archive["joint_mask"].astype(np.float32)      # (16,)

            # Validate shapes
            if heatmaps.shape != (NUM_JOINTS, HEATMAP_SIZE, HEATMAP_SIZE):
                raise ValueError(f"Bad heatmap shape in {heatmap_path}: {heatmaps.shape}")
            if mask.shape != (NUM_JOINTS,):
                raise ValueError(f"Bad joint mask shape in {heatmap_path}: {mask.shape}")

            # Normalize image to [-1, 1] range (MobileNetV2 preprocessing)
            # Formula: pixel / 127.5 - 1.0 maps [0, 255] → [-1, 1]
            images[i] = image / 127.5 - 1.0

            # Convert heatmaps from (16, 64, 64) → (64, 64, 16) channels-last format
            hm = np.transpose(heatmaps, (1, 2, 0))

            # Broadcast the per-joint mask (16,) to spatial dimensions (64, 64, 16)
            # so the loss function can mask out invisible joints pixel-by-pixel
            mask_map = np.broadcast_to(
                mask.reshape(1, 1, NUM_JOINTS),
                (HEATMAP_SIZE, HEATMAP_SIZE, NUM_JOINTS)
            )

            # Pack heatmaps and masks into a single (64, 64, 32) tensor
            targets[i] = np.concatenate([hm, mask_map], axis=-1)

        return images, targets


# ======================= LOSS FUNCTION =======================
def masked_heatmap_mse(y_true, y_pred):
    """
    Custom masked MSE loss function.

    VIVA: This loss function only computes error on VISIBLE joints. If a joint
    is occluded or outside the image, its mask = 0 and it contributes zero gradient.
    This prevents the model from being penalized for joints it cannot possibly predict.

    How it works:
    1. Split the packed target into heatmaps (first 16 channels) and masks (last 16)
    2. Compute squared error: (prediction - ground_truth)^2
    3. Multiply by mask to zero out invisible joints
    4. Normalize by the number of visible spatial elements
    """
    # Unpack the 32-channel target
    true_heatmaps = y_true[..., :NUM_JOINTS]  # (batch, 64, 64, 16) — ground truth
    masks = y_true[..., NUM_JOINTS:]            # (batch, 64, 64, 16) — visibility

    # Element-wise squared error, masked to only count visible joints
    squared_error = tf.square(true_heatmaps - y_pred) * masks

    # Sum across spatial and joint dimensions, normalize by visible count
    numerator = tf.reduce_sum(squared_error, axis=[1, 2, 3])
    denominator = tf.reduce_sum(masks, axis=[1, 2, 3]) * (HEATMAP_SIZE * HEATMAP_SIZE)
    per_sample = numerator / tf.maximum(denominator, 1.0)

    return tf.reduce_mean(per_sample)


# ======================= MODEL ARCHITECTURE =======================
def build_model():
    """
    Builds the FitnessVision V2 pose estimation model.

    VIVA: Architecture breakdown:
    ┌──────────────────────────────────────────────────────┐
    │  ENCODER: MobileNetV2 (ImageNet pretrained, FROZEN)  │
    │  Input (256x256x3) → Backbone feature extraction     │
    │                                                      │
    │  Skip connections extracted at 4 spatial resolutions: │
    │    skip_64: block_3_expand_relu  → 64x64 features    │
    │    skip_32: block_6_expand_relu  → 32x32 features    │
    │    skip_16: block_13_expand_relu → 16x16 features    │
    │    bottleneck: out_relu          → 8x8 features      │
    └──────────────────────────────────────────────────────┘
                           ↓
    ┌──────────────────────────────────────────────────────┐
    │  DECODER: Progressive upsampling with skip fusions   │
    │    8x8 → 16x16 (concat with skip_16) → Conv×2       │
    │    16x16 → 32x32 (concat with skip_32) → Conv×2     │
    │    32x32 → 64x64 (concat with skip_64) → Conv×2     │
    └──────────────────────────────────────────────────────┘
                           ↓
    ┌──────────────────────────────────────────────────────┐
    │  HEAD: 1x1 Conv → sigmoid → 16 heatmaps (64x64)     │
    └──────────────────────────────────────────────────────┘
    """
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="image")

    # Load MobileNetV2 pretrained on ImageNet (1.4M images, 1000 classes)
    # This gives us powerful feature extraction without training from scratch
    backbone = tf.keras.applications.MobileNetV2(
        input_tensor=inputs,
        include_top=False,       # Remove the classification head
        weights="imagenet"       # Use ImageNet pretrained weights
    )

    # FREEZE the entire backbone — this is the key decision for V2!
    # Only decoder weights will be updated during training.
    # VIVA: Freezing means backbone.trainable = False, so gradient
    # computation stops at the backbone boundary. This saves memory
    # and prevents destroying the pretrained features.
    backbone.trainable = False

    # Extract skip connections at multiple spatial scales
    # These intermediate feature maps carry both low-level (edges) and
    # high-level (body parts) information at different resolutions
    skip_64 = backbone.get_layer("block_3_expand_relu").output   # 64x64 resolution
    skip_32 = backbone.get_layer("block_6_expand_relu").output   # 32x32 resolution
    skip_16 = backbone.get_layer("block_13_expand_relu").output  # 16x16 resolution
    x = backbone.get_layer("out_relu").output                     # 8x8 bottleneck

    def decoder_block(x, skip, filters, name):
        """
        One decoder stage: upsample → concatenate skip connection → 2× Conv+BN+ReLU.

        VIVA: Bilinear upsampling doubles spatial resolution, then we concatenate
        the skip connection (which has fine spatial details the bottleneck lost).
        Two conv layers refine the combined features.
        """
        x = tf.keras.layers.UpSampling2D(
            size=(2, 2), interpolation="bilinear", name=f"{name}_upsample"
        )(x)
        x = tf.keras.layers.Concatenate(name=f"{name}_concat")([x, skip])
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False, name=f"{name}_conv1"
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"{name}_bn1")(x)
        x = tf.keras.layers.ReLU(name=f"{name}_relu1")(x)
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False, name=f"{name}_conv2"
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"{name}_bn2")(x)
        return tf.keras.layers.ReLU(name=f"{name}_relu2")(x)

    # Progressive decoder: 8x8 → 16x16 → 32x32 → 64x64
    x = decoder_block(x, skip_16, 256, "decoder_16")   # 8→16, fuse with 16x16 skip
    x = decoder_block(x, skip_32, 128, "decoder_32")   # 16→32, fuse with 32x32 skip
    x = decoder_block(x, skip_64, 64, "decoder_64")    # 32→64, fuse with 64x64 skip

    # Final 1x1 convolution: project 64 channels → 16 joint heatmaps
    # Sigmoid activation bounds predictions to [0, 1] matching Gaussian heatmap targets
    outputs = tf.keras.layers.Conv2D(
        NUM_JOINTS, 1, activation="sigmoid", name="joint_heatmaps"
    )(x)

    model = tf.keras.Model(inputs, outputs, name="FitnessVision_V2_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=masked_heatmap_mse
    )
    return model


# ======================= PCK EVALUATION =======================
def evaluate_pck(model, sequence, threshold=3.0):
    """
    Computes Percentage of Correct Keypoints (PCK) at a given pixel threshold.

    VIVA: PCK@3 means "what fraction of predicted joint locations are within
    3 pixels of the ground truth on the 64x64 heatmap?"
    - Find the peak (argmax) location in both predicted and true heatmaps
    - Compute Euclidean distance between them
    - If distance ≤ threshold → correct prediction
    """
    correct = 0
    total = 0

    for batch_index in range(len(sequence)):
        images, packed_targets = sequence[batch_index]
        true_hm = packed_targets[..., :NUM_JOINTS]
        # Extract visibility mask: take mask value from one spatial location
        masks = packed_targets[:, 0, 0, NUM_JOINTS:] > 0.5
        predicted_hm = model.predict(images, verbose=0)

        for b in range(images.shape[0]):
            for joint in range(NUM_JOINTS):
                if not masks[b, joint]:
                    continue  # Skip invisible joints

                true_map = true_hm[b, :, :, joint]
                pred_map = predicted_hm[b, :, :, joint]

                # Find peak locations using argmax on flattened array
                ty, tx = np.unravel_index(np.argmax(true_map), true_map.shape)
                py, px = np.unravel_index(np.argmax(pred_map), pred_map.shape)

                # Euclidean distance between predicted and true peak
                distance = float(np.hypot(tx - px, ty - py))
                correct += distance <= threshold
                total += 1

    return (correct / total * 100.0) if total else float("nan"), total


# ======================= MAIN TRAINING LOOP =======================
def main():
    """
    Complete training pipeline:
    1. Load dataset records from JSON annotations
    2. Create lazy data generators for train and validation splits
    3. Build the frozen MobileNetV2 + decoder model
    4. Train with EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint callbacks
    5. Evaluate PCK@3 on the validation set
    6. Save model, training history, and text report
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    log = []

    def say(message):
        """Prints and logs a message for the final report."""
        print(message, flush=True)
        log.append(message)

    try:
        # Load dataset annotations
        train_records = load_records("train")
        val_records = load_records("validation")
        say(f"Training samples: {len(train_records):,}")
        say(f"Validation samples: {len(val_records):,}")
        say(f"TensorFlow version: {tf.__version__}")
        say(f"Visible GPUs: {tf.config.list_physical_devices('GPU')}")
        say(f"Batch size: {BATCH_SIZE}; epochs: {EPOCHS}")

        # Create Keras Sequence generators (lazy batch loading from disk)
        train_sequence = PoseSequence(train_records, "train", shuffle=True)
        val_sequence = PoseSequence(val_records, "validation", shuffle=False)

        # Build the model (MobileNetV2 frozen backbone + trainable decoder)
        say("Building MobileNetV2 pose model (backbone FROZEN)...")
        model = build_model()
        model.summary()

        # Keras callbacks for training automation
        callbacks = [
            # Save the best model whenever validation loss improves
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(CHECKPOINT_DIR / "best_model.keras"),
                monitor="val_loss",
                save_best_only=True,
                verbose=1
            ),
            # Stop training if validation loss doesn't improve for 6 epochs
            # VIVA: This prevents overfitting — if the model stops learning
            # useful features, we halt training and restore the best weights
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=6,
                restore_best_weights=True,
                verbose=1
            ),
            # Reduce learning rate by 50% if validation loss plateaus for 3 epochs
            # VIVA: When the loss stops decreasing, a smaller learning rate
            # allows finer weight adjustments near the loss minimum
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1
            ),
            # Log epoch-level metrics to CSV for later analysis
            tf.keras.callbacks.CSVLogger(str(OUTPUT_DIR / "epoch_log.csv"))
        ]

        # Launch training!
        say("Starting training. Checkpoints will be saved after each best epoch.")
        history = model.fit(
            train_sequence,
            validation_data=val_sequence,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1
        )

        # Save the final model (may differ from best if early stopping triggered)
        model.save(MODEL_PATH)
        say(f"Saved final model: {MODEL_PATH}")

        # Evaluate PCK@3 on the validation set
        say("Calculating validation PCK@3 heatmap pixels...")
        pck, visible_joint_count = evaluate_pck(model, val_sequence, threshold=3.0)
        elapsed_minutes = (time.time() - start) / 60.0

        # Save training history as JSON for visualization
        history_dict = {
            key: [float(v) for v in values]
            for key, values in history.history.items()
        }
        HISTORY_PATH.write_text(
            json.dumps(history_dict, indent=2), encoding="utf-8"
        )

        best_val_loss = min(history.history.get("val_loss", [float("nan")]))
        say(f"Best validation loss: {best_val_loss:.6f}")
        say(f"Validation PCK@3: {pck:.2f}% ({visible_joint_count:,} visible joint targets)")
        say(f"Elapsed time: {elapsed_minutes:.1f} minutes")
        say("Training status: COMPLETED")

        # Generate human-readable training report
        report = [
            "FitnessVision V2 Training Report",
            "=" * 40,
            f"Training samples: {len(train_records):,}",
            f"Validation samples: {len(val_records):,}",
            f"Input shape: ({IMAGE_SIZE}, {IMAGE_SIZE}, 3)",
            f"Target heatmap shape: ({HEATMAP_SIZE}, {HEATMAP_SIZE}, {NUM_JOINTS})",
            f"Joint supervision: visibility-masked MSE",
            "Architecture: ImageNet MobileNetV2 encoder + multi-scale decoder",
            "Backbone: FROZEN for this initial training run",
            f"Batch size: {BATCH_SIZE}",
            f"Maximum epochs: {EPOCHS}",
            f"Learning rate: {LEARNING_RATE}",
            f"Best validation loss: {best_val_loss:.6f}",
            f"Validation PCK@3 heatmap pixels: {pck:.2f}%",
            f"Visible validation joint targets: {visible_joint_count:,}",
            f"Elapsed time: {elapsed_minutes:.1f} minutes",
            f"Final model: {MODEL_PATH}",
            f"Best checkpoint: {CHECKPOINT_DIR / 'best_model.keras'}",
            f"History: {HISTORY_PATH}",
            "",
            "Note: PCK@3 uses a fixed 3-pixel threshold on the 64x64 heatmap grid.",
            "Compare this metric with prior runs only when preprocessing and evaluation",
            "definitions are identical.",
        ]
        REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
        say(f"Report saved: {REPORT_PATH}")

    except Exception as error:
        # Graceful error handling — save failure report before crashing
        elapsed_minutes = (time.time() - start) / 60.0
        failure_report = [
            "FitnessVision V2 Training Report",
            "=" * 40,
            "Training status: FAILED",
            f"Error: {error}",
            f"Elapsed time: {elapsed_minutes:.1f} minutes",
            "",
            "Full traceback:",
            traceback.format_exc()
        ]
        REPORT_PATH.write_text("\n".join(failure_report), encoding="utf-8")
        print("\n".join(failure_report), flush=True)
        raise


if __name__ == "__main__":
    main()
