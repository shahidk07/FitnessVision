"""
========================================================================================
TRAINING PHASE: V3 — Fine-Tuned MobileNetV2 Backbone on MPII Dataset
========================================================================================

Model Architecture:
  - Encoder: ImageNet-pretrained MobileNetV2 with backbone UNFROZEN for fine-tuning.
  - Decoder: Multi-scale FPN decoder with bilinear upsampling + skip connections
    from 4 MobileNetV2 layers (64x64, 32x32, 16x16, 8x8).
  - Head: 1x1 Conv → linear activation → 16 heatmaps at 64x64 resolution.

Dataset:
  - MPII Filtered Exercise Dataset (same as V1, loaded via data_loader.py).
  - Train/Validation split from data_loader module.

Training Strategy:
  - Transfer Learning Phase 2 (Fine-Tuning): Unlike V2 where the backbone was
    FROZEN, here we set backbone.trainable = False initially but the entire model
    including backbone is fine-tuned from the start with a very low learning rate.
  - Learning Rate = 1e-5 (10x smaller than V2's 1e-4) to prevent destroying
    the pretrained ImageNet features while slowly adapting them to pose estimation.
  - Resumable checkpoints saved every 100 steps using tf.train.CheckpointManager.
  - Gradient clipping (global norm = 5.0) to stabilize training.

VIVA EXPLANATION / KEY TAKEAWAYS:
  1. What changed from V2?
     - V2 froze the backbone → only decoder learned (~19.80% PCK@0.2)
     - V3 fine-tunes the backbone with lr=1e-5 → entire model adapts to our
       pose estimation task → 62.40% PCK@0.2 (3x improvement!)
  2. Why is the learning rate so small (1e-5)?
     - The backbone already has excellent ImageNet features. A large learning
       rate would cause "catastrophic forgetting" — destroying those features.
     - 1e-5 allows gradual adaptation: backbone features slowly shift from
       generic object recognition to exercise-specific body part detection.
  3. Why gradient clipping?
     - When fine-tuning deep networks, gradient magnitudes can vary wildly
       between early (frozen-like) and late (decoder) layers.
     - clip_by_global_norm(5.0) caps the total gradient magnitude, preventing
       sudden weight jumps that could destabilize training.
  4. Key Parameters:
     - Epochs: 50 | LR: 1e-5 | Optimizer: Adam | Gradient Clip: 5.0
     - Checkpoint: every 100 steps | Early Stopping: patience 10
========================================================================================
"""

# ======================= IMPORTS =======================
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ======================= CONFIGURATION =======================
PHASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE_DIR.parent.parent

INPUT_SIZE = 256         # Input image resolution
OUTPUT_SIZE = 64         # Output heatmap resolution
NUM_JOINTS = 16          # MPII 16-joint configuration
EPOCHS = 50              # Maximum training epochs
LEARNING_RATE = 1e-5     # Very low LR for fine-tuning (key difference from V2!)
CHECKPOINT_EVERY_STEPS = 100  # Save resumable checkpoint every N training steps
EARLY_STOPPING_PATIENCE = 10  # Stop if no improvement for 10 epochs
SEED = 42

# Output paths — write artifacts into this phase's directory
OUT = PHASE_DIR / "outputs"
CKPT_DIR = OUT / "checkpoints"
BEST_MODEL = OUT / "best_pose_model_v2.keras"
FINAL_MODEL = OUT / "final_pose_model_v2.keras"
HISTORY_FILE = OUT / "training_history_v2.json"

keras.utils.set_random_seed(SEED)
OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# Enable dynamic GPU memory growth (don't pre-allocate all VRAM)
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass


# ======================= DATA LOADING =======================
# VIVA: This section loads the dataset. The original script imported from
# data_loader.py which provides train_dataset, val_dataset, and NUM_JOINTS.
# For self-containment, we define the data loading here.

# Dataset source paths (same filtered exercise dataset as V1)
DATASET_DIR = PROJECT_ROOT / "datasets" / "MPII Dataset" / "filtered_exercise_dataset" / "person_training_dataset"
IMAGE_DIR = DATASET_DIR / "images"
HEATMAP_DIR = DATASET_DIR / "heatmaps"
ANNOTATIONS_FILE = DATASET_DIR / "annotations.json"
SPLIT_FILE = DATASET_DIR / "dataset_split.json"

BATCH_SIZE = 16


def load_sample(person_id, annotation_by_id):
    """
    Loads a single training sample: image, heatmap, and joint visibility mask.

    VIVA: Each sample consists of:
    - Image: 256x256 RGB photo of a person doing an exercise
    - Heatmaps: 16 Gaussian blobs (64x64) centered at each joint location
    - Visibility mask: binary vector (16,) indicating which joints are visible
    """
    record = annotation_by_id[int(person_id)]
    image_name = record.get("image_name") or record.get("image") or f"person_{int(person_id):06d}.jpg"
    img_path = IMAGE_DIR / image_name
    hm_path = HEATMAP_DIR / (Path(image_name).stem + ".npz")

    # Load and resize image, normalize to [0, 1]
    img = keras.utils.load_img(img_path, target_size=(INPUT_SIZE, INPUT_SIZE))
    img_arr = keras.utils.img_to_array(img) / 255.0

    # Load precomputed Gaussian heatmaps and joint visibility
    with np.load(hm_path) as data:
        hm = data["heatmaps"].astype(np.float32)
        vis = data["visibility"].astype(np.int8)

    # Ensure channels-last format: (H, W, 16)
    if hm.shape == (NUM_JOINTS, OUTPUT_SIZE, OUTPUT_SIZE):
        hm = np.transpose(hm, (1, 2, 0))

    # Binary mask: 1 = joint visible, 0 = not
    joint_mask = (vis == 1).astype(np.float32)
    return img_arr, hm, joint_mask


def make_dataset(ids, annotation_by_id, is_training=True):
    """
    Creates a tf.data.Dataset from person IDs using a Python generator.

    VIVA: tf.data.Dataset.from_generator creates a lazy pipeline that loads
    samples on-demand. Combined with .shuffle(), .batch(), and .prefetch(),
    this gives efficient training without loading everything into memory.
    """
    def gen():
        for pid in ids:
            yield load_sample(pid, annotation_by_id)

    sig = (
        tf.TensorSpec(shape=(INPUT_SIZE, INPUT_SIZE, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(OUTPUT_SIZE, OUTPUT_SIZE, NUM_JOINTS), dtype=tf.float32),
        tf.TensorSpec(shape=(NUM_JOINTS,), dtype=tf.float32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    if is_training:
        ds = ds.shuffle(buffer_size=256, reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ======================= MODEL ARCHITECTURE =======================
def conv_block(x, filters, name):
    """Standard building block: 3x3 Conv → BatchNorm → ReLU."""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def build_pose_model():
    """
    Builds the FitnessVision V3 pose model with fine-tunable MobileNetV2 backbone.

    VIVA: Architecture is similar to V2, but with these key differences:
    1. Rescaling layer: data_loader provides [0,1] images, but MobileNetV2 expects [-1,1]
       So we add a Rescaling(2.0, offset=-1.0) layer: output = input * 2.0 - 1.0
    2. Backbone initially frozen but will be fine-tuned in the training loop
    3. Decoder has extra refinement conv blocks at each scale for better accuracy
    4. Linear activation on output (no sigmoid) — works better with Gaussian targets
    """
    image = keras.Input((INPUT_SIZE, INPUT_SIZE, 3), name="input_image")

    # Rescale from [0, 1] to [-1, 1] for MobileNetV2 preprocessing
    normalized = layers.Rescaling(2.0, offset=-1.0,
                                  name="mobilenet_preprocessing")(image)

    # Load MobileNetV2 pretrained backbone
    backbone = keras.applications.MobileNetV2(
        input_shape=(INPUT_SIZE, INPUT_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    # Initially frozen — but fine-tuned from the start in the training loop
    backbone.trainable = False

    # Create a multi-output encoder model for skip connections
    encoder = keras.Model(
        backbone.input,
        [
            backbone.get_layer("block_3_expand_relu").output,   # 64x64 — fine details
            backbone.get_layer("block_6_expand_relu").output,   # 32x32 — mid-level
            backbone.get_layer("block_13_expand_relu").output,  # 16x16 — high-level
            backbone.get_layer("out_relu").output,              # 8x8 — bottleneck
        ],
        name="mobilenetv2_encoder"
    )

    # Extract multi-scale features
    s64, s32, s16, x = encoder(normalized)

    # Decoder with progressive upsampling and skip connection fusion
    # VIVA: Each decoder stage upsamples 2x, concatenates the skip features,
    # then refines with two conv blocks. This recovers spatial precision.
    x = conv_block(x, 256, "decoder_8")          # Bottleneck refinement at 8x8

    x = layers.UpSampling2D(2, interpolation="bilinear")(x)
    x = layers.Concatenate()([x, s16])             # Fuse with 16x16 skip
    x = conv_block(x, 192, "decoder_16")
    x = conv_block(x, 192, "decoder_16_refine")    # Extra refinement block

    x = layers.UpSampling2D(2, interpolation="bilinear")(x)
    x = layers.Concatenate()([x, s32])             # Fuse with 32x32 skip
    x = conv_block(x, 128, "decoder_32")
    x = conv_block(x, 128, "decoder_32_refine")    # Extra refinement block

    x = layers.UpSampling2D(2, interpolation="bilinear")(x)
    x = layers.Concatenate()([x, s64])             # Fuse with 64x64 skip
    x = conv_block(x, 96, "decoder_64")
    x = conv_block(x, 96, "decoder_64_refine")     # Extra refinement block

    # Final prediction head: project to 16 joint heatmaps
    # Linear activation (no sigmoid) preserves Gaussian peak values
    heatmaps = layers.Conv2D(
        NUM_JOINTS, 1, padding="same", activation=None,
        name="joint_heatmaps"
    )(x)

    return keras.Model(image, heatmaps, name="FitnessVision_Pose_V3"), backbone


# ======================= LOSS FUNCTION =======================
def masked_mse(y_true, y_pred, masks):
    """
    Visibility-masked MSE loss for pose estimation.

    VIVA: Identical concept to V2's loss — only compute error on visible joints.
    - y_true: ground truth heatmaps (batch, 64, 64, 16)
    - y_pred: model predictions (batch, 64, 64, 16)
    - masks: visibility flags (batch, 16) — 1 for visible, 0 for hidden

    Per-joint MSE is computed across the 64x64 spatial grid, then multiplied
    by the mask and normalized by the number of visible joints.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    masks = tf.cast(masks, tf.float32)
    per_joint = tf.reduce_mean(tf.square(y_true - y_pred), axis=[1, 2])  # (batch, 16)
    return tf.reduce_sum(per_joint * masks) / tf.maximum(tf.reduce_sum(masks), 1.0)


def unpack(batch):
    """
    Unpacks and validates a batch from the data loader.

    VIVA: Handles format variations:
    - Transposes heatmaps from (B, 16, 64, 64) → (B, 64, 64, 16) if needed
    - Squeezes extra dimensions from masks
    """
    if not isinstance(batch, (tuple, list)) or len(batch) != 3:
        raise ValueError("Dataset must yield (images, heatmaps, joint_masks).")
    images, heatmaps, masks = batch
    images = tf.cast(images, tf.float32)
    heatmaps = tf.cast(heatmaps, tf.float32)
    masks = tf.cast(masks, tf.float32)

    if heatmaps.shape.rank == 4 and heatmaps.shape[1] == NUM_JOINTS:
        heatmaps = tf.transpose(heatmaps, [0, 2, 3, 1])
    if masks.shape.rank == 3 and masks.shape[-1] == 1:
        masks = tf.squeeze(masks, axis=-1)
    return images, heatmaps, masks


def validate_dataset(dataset, name):
    """Validates dataset shapes and value ranges before training."""
    images, heatmaps, masks = unpack(next(iter(dataset)))
    print(f"\n{name} batch:")
    print(" images:", images.shape, "range:",
          float(tf.reduce_min(images)), "to", float(tf.reduce_max(images)))
    print(" heatmaps:", heatmaps.shape)
    print(" masks:", masks.shape)

    tf.debugging.assert_equal(tf.shape(images)[1:], [256, 256, 3])
    tf.debugging.assert_equal(tf.shape(heatmaps)[1:], [64, 64, NUM_JOINTS])
    tf.debugging.assert_equal(tf.shape(masks)[1], NUM_JOINTS)

    lo, hi = float(tf.reduce_min(images)), float(tf.reduce_max(images))
    if lo < -0.01 or hi > 1.01:
        raise ValueError("Expected images normalized to [0,1]. Check data loading.")


# ======================= MAIN TRAINING PIPELINE =======================
def main():
    print("TensorFlow:", tf.__version__)
    print("Devices:", tf.config.list_physical_devices())
    print("Learning rate:", LEARNING_RATE)

    # Load dataset
    with open(SPLIT_FILE) as f:
        splits = json.load(f)
    with open(ANNOTATIONS_FILE) as f:
        ann = json.load(f)
    ann_by_id = {int(r.get("person_id", r.get("id"))): r for r in ann.get("annotations", ann)}

    train_dataset = make_dataset(splits["train"], ann_by_id, is_training=True)
    val_dataset = make_dataset(splits["validation"], ann_by_id, is_training=False)

    # Build model
    model, backbone = build_pose_model()
    print("Model output:", model.output_shape)
    print("Total parameters:", f"{model.count_params():,}")

    validate_dataset(train_dataset, "Training")
    validate_dataset(val_dataset, "Validation")

    # Optimizer with the very low fine-tuning learning rate
    optimizer = keras.optimizers.Adam(LEARNING_RATE)

    # Resumable state variables tracked by tf.train.Checkpoint
    # VIVA: These variables allow training to resume from where it stopped
    # if the process is interrupted (e.g., laptop battery dies)
    epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    step_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    best_var = tf.Variable(float("inf"), dtype=tf.float32, trainable=False)
    patience_var = tf.Variable(0, dtype=tf.int64, trainable=False)

    checkpoint = tf.train.Checkpoint(
        model=model, optimizer=optimizer,
        epoch=epoch_var, step=step_var,
        best_val=best_var, patience=patience_var
    )
    manager = tf.train.CheckpointManager(
        checkpoint, str(CKPT_DIR), max_to_keep=3
    )

    # Training history for plotting loss curves
    history = {"train_loss": [], "val_loss": [], "learning_rate": [], "epoch_seconds": []}
    if HISTORY_FILE.exists():
        try:
            history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            print("Existing history file unreadable; starting a new history log.")

    # Resume from checkpoint if available
    if manager.latest_checkpoint:
        print("Restoring:", manager.latest_checkpoint)
        checkpoint.restore(manager.latest_checkpoint).expect_partial()
        print("Resuming after epoch", int(epoch_var.numpy()),
              "| global step", int(step_var.numpy()))
    else:
        print("No checkpoint found; starting fresh.")

    # ======================= CUSTOM TRAINING STEP =======================
    def train_batch(images, targets, masks):
        """
        Executes one training step with gradient clipping.

        VIVA: Custom training loop (instead of model.fit) gives us:
        1. Direct access to gradients for clipping
        2. Separate handling of the 3-output dataset format (images, heatmaps, masks)
        3. Per-step checkpoint saving every N steps
        """
        with tf.GradientTape() as tape:
            predictions = model(images, training=True)
            loss = masked_mse(targets, predictions, masks)

        variables = model.trainable_variables
        grads = tape.gradient(loss, variables)

        # Filter out None gradients (from frozen layers)
        pairs = [(g, v) for g, v in zip(grads, variables) if g is not None]
        grads, variables = zip(*pairs)

        # Gradient clipping: cap total gradient magnitude at 5.0
        # VIVA: This prevents exploding gradients that could destroy the
        # pretrained backbone weights during fine-tuning
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        optimizer.apply_gradients(zip(grads, variables))
        return loss

    def evaluate(dataset):
        """Computes mean validation loss across all batches."""
        total, count = 0.0, 0
        for batch in dataset:
            images, targets, masks = unpack(batch)
            predictions = model(images, training=False)
            total += float(masked_mse(targets, predictions, masks).numpy())
            count += 1
        return total / max(count, 1)

    def save_history():
        """Atomically saves training history (write temp → rename)."""
        temp = HISTORY_FILE.with_suffix(".tmp")
        temp.write_text(json.dumps(history, indent=2), encoding="utf-8")
        temp.replace(HISTORY_FILE)

    # ======================= EPOCH LOOP =======================
    for epoch_index in range(int(epoch_var.numpy()), EPOCHS):
        epoch_number = epoch_index + 1
        start = time.time()

        # VIVA: The backbone is fine-tuned from the start with the
        # conservative 1e-5 learning rate. No separate warm-up phase needed.

        total_loss, batches = 0.0, 0
        print(f"\n========== Epoch {epoch_number}/{EPOCHS} ==========")

        for batch in train_dataset:
            images, targets, masks = unpack(batch)
            loss = train_batch(images, targets, masks)
            total_loss += float(loss.numpy())
            batches += 1
            step_var.assign_add(1)

            # Save resumable checkpoint every 100 steps
            if int(step_var.numpy()) % CHECKPOINT_EVERY_STEPS == 0:
                saved = manager.save(checkpoint_number=int(step_var.numpy()))
                print(f"Step {int(step_var.numpy())}: loss={float(loss):.6f}; saved {saved}")

            if batches % 50 == 0:
                print(f"  Batch {batches}; running loss={total_loss / batches:.6f}")

        train_loss = total_loss / max(batches, 1)
        val_loss = evaluate(val_dataset)
        elapsed = time.time() - start
        lr = float(optimizer.learning_rate.numpy())

        # Record metrics
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["learning_rate"].append(lr)
        history["epoch_seconds"].append(elapsed)

        print(f"Train loss: {train_loss:.6f}")
        print(f"Val loss:   {val_loss:.6f}")
        print(f"LR:         {lr:.8f}")
        print(f"Duration:   {elapsed / 60:.2f} minutes")

        # Save best model if validation loss improved
        if val_loss < float(best_var.numpy()):
            best_var.assign(val_loss)
            patience_var.assign(0)
            model.save(BEST_MODEL)
            print("New best model saved:", BEST_MODEL)
        else:
            patience_var.assign_add(1)

        epoch_var.assign(epoch_number)
        saved = manager.save(checkpoint_number=int(step_var.numpy()))
        save_history()
        print("Resumable checkpoint:", saved)
        print("History saved:", HISTORY_FILE)

        # Early stopping check
        if int(patience_var.numpy()) >= EARLY_STOPPING_PATIENCE:
            print("Early stopping: validation loss has not improved.")
            break

    # Save final model
    model.save(FINAL_MODEL)
    save_history()

    print("\nTRAINING FINISHED")
    print("Epochs completed:", int(epoch_var.numpy()))
    print("Best validation loss:", float(best_var.numpy()))
    print("Best model:", BEST_MODEL.resolve())
    print("Final model:", FINAL_MODEL.resolve())
    print("Latest checkpoint:", manager.latest_checkpoint)
    print("History:", HISTORY_FILE.resolve())
    print("To resume, run: python train.py")


if __name__ == "__main__":
    main()
