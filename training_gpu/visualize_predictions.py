import os
import json
import tensorflow as tf
from tensorflow.keras.models import load_model
from datasets_tf import UnifiedTFDataGenerator, load_unified_dataset_records, create_tf_dataset

# ------------------- Configuration -------------------
# Model checkpoint
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'training_outputs', 'scratch_12h', 'best_scratch_16j.keras'))
# Test split JSON location (relative to repo root)
TEST_SPLIT_JSON = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets', 'Unified_Pose_Dataset', 'splits', 'test.json'))
# Where to store visualisations (20‑30 samples)
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'visualizations', 'pose_vision_16j'))
os.makedirs(OUT_DIR, exist_ok=True)

# Number of samples to visualise (adjustable)
NUM_SAMPLES = 30

# ------------------- Helper functions -------------------
def heatmaps_to_coords(heatmaps):
    """Convert heat‑map tensor (B,H,W,J) to normalized (x,y) coordinates per joint.
    Returns shape (B,J,2) with values in [0,1]."""
    shape = tf.shape(heatmaps)
    batch = shape[0]
    H = shape[1]
    W = shape[2]
    J = shape[3]
    flat = tf.reshape(heatmaps, (batch, H * W, J))
    idx = tf.argmax(flat, axis=1, output_type=tf.int32)  # (B,J)
    y = idx // W
    x = idx % W
    y = tf.cast(y, tf.float32) / tf.cast(H, tf.float32)
    x = tf.cast(x, tf.float32) / tf.cast(W, tf.float32)
    return tf.stack([x, y], axis=-1)

# ------------------- Load model & data -------------------
# Set mixed‑precision policy used during training
tf.keras.mixed_precision.set_global_policy('mixed_float16')
# Import custom loss class used when the model was saved
from models_tf import MaskedHeatmapMSELoss
# ------------------- Load model safely -------------------
# Try standard Keras load (handles .keras SavedModel).
try:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        custom_objects={'MaskedHeatmapMSELoss': MaskedHeatmapMSELoss}
    )
    print('Model loaded via tf.keras.models.load_model')
except Exception as e_load:
    print('Standard load failed:', e_load)
    # Fallback: load as a generic SavedModel and extract the inference function.
    try:
        loaded = tf.saved_model.load(MODEL_PATH)
        infer = loaded.signatures.get('serving_default')
        if infer is None:
            # Some models expose a default callable directly.
            model = loaded
        else:
            class WrappedModel:
                def __call__(self, inputs, training=False):
                    # Expect inputs under key 'input_1' or similar; use first tensor.
                    result = infer(tf.convert_to_tensor(inputs))
                    # Return the first output tensor.
                    return list(result.values())[0]
            model = WrappedModel()
        print('Model loaded via tf.saved_model.load fallback')
    except Exception as e_fallback:
        print('Fallback load also failed:', e_fallback)
        raise


# Build test tf.data pipeline (no augmentation, no shuffling)
batch_size = 32

def get_test_dataset():
    from pathlib import Path
    dataset_root = Path(TEST_SPLIT_JSON).parents[1]
    records = load_unified_dataset_records(dataset_root, split='test')
    return create_tf_dataset(records, dataset_root, batch_size=batch_size, is_training=False)

test_ds = get_test_dataset()

# ------------------- Visualisation loop -------------------
import matplotlib.pyplot as plt

samples_drawn = 0
for img_batch, packed_batch in test_ds:
    gt_heatmaps = packed_batch[..., :16]  # ground‑truth heatmaps
    pred_heatmaps = model(img_batch, training=False)  # model outputs heatmaps
    gt_coords = heatmaps_to_coords(gt_heatmaps).numpy()
    pred_coords = heatmaps_to_coords(pred_heatmaps).numpy()
    imgs = (img_batch.numpy() + 1.0) / 2.0  # convert back to [0,1] for display
    for i in range(imgs.shape[0]):
        if samples_drawn >= NUM_SAMPLES:
            break
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        # Ground truth
        axes[0].imshow(imgs[i])
        axes[0].scatter(gt_coords[i,:,0]*256, gt_coords[i,:,1]*256, c='g', label='GT')
        axes[0].set_title('Ground Truth')
        axes[0].axis('off')
        # Prediction
        axes[1].imshow(imgs[i])
        axes[1].scatter(pred_coords[i,:,0]*256, pred_coords[i,:,1]*256, c='r', marker='x', label='Pred')
        axes[1].set_title('Prediction')
        axes[1].axis('off')
        axes[0].legend(loc='lower left')
        out_path = os.path.join(OUT_DIR, f'sample_{samples_drawn:03d}.png')
        plt.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved {out_path}')
        samples_drawn += 1
    if samples_drawn >= NUM_SAMPLES:
        break

print(f'Generated {samples_drawn} visualisations in {OUT_DIR}')
