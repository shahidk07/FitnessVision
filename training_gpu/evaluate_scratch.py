import os
import json
import tensorflow as tf
from tensorflow.keras.models import load_model
from datasets_tf import UnifiedTFDataGenerator, load_unified_dataset_records, create_tf_dataset

batch_size = 32  # batch size for evaluation
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'training_outputs', 'scratch_12h', 'best_scratch_16j.keras'))
TEST_SPLIT_JSON = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets', 'Unified_Pose_Dataset', 'splits', 'test.json'))
RESULTS_JSON = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'training_outputs', 'scratch_12h', 'test_metrics.json'))


# Load model
model = load_model(MODEL_PATH, compile=False)

# Prepare test dataset
def get_test_dataset():
    from pathlib import Path
    # Resolve dataset root (parent of 'splits' folder)
    dataset_root = Path(TEST_SPLIT_JSON).parents[1]
    # Load records for the test split
    records = load_unified_dataset_records(dataset_root, split='test')
    # Build tf.data.Dataset (no augmentation, no shuffling)
    return create_tf_dataset(records, dataset_root, batch_size=batch_size, is_training=False)

test_gen = get_test_dataset()

# Evaluation loop
loss_fn = tf.keras.losses.MeanSquaredError()
total_loss = 0.0
total_pck = 0.0
num_batches = 0

def compute_pck(y_true, y_pred, threshold=0.5):
    # Assume y_true and y_pred are of shape (batch, joints, 2) in normalized image coordinates
    diff = tf.norm(y_true - y_pred, axis=-1)  # Euclidean distance per joint
    # Normalized by a reference length (e.g., torso size). Here we use simple max span of true keypoints.
    max_span = tf.reduce_max(tf.norm(y_true - tf.reduce_mean(y_true, axis=1, keepdims=True), axis=-1), axis=1)
    normalized = diff / tf.expand_dims(max_span, -1)
    correct = tf.reduce_sum(tf.cast(normalized < threshold, tf.float32), axis=1)  # per sample
    total_keypoints = tf.cast(tf.shape(y_true)[1], tf.float32)
    return tf.reduce_mean(correct / total_keypoints)

def heatmaps_to_coords(heatmaps):
    # heatmaps: (batch, H, W, joints)
    shape = tf.shape(heatmaps)
    batch = shape[0]
    H = shape[1]
    W = shape[2]
    J = shape[3]
    flat = tf.reshape(heatmaps, (batch, H * W, J))
    idx = tf.argmax(flat, axis=1, output_type=tf.int32)  # (batch, J)
    y = idx // W
    x = idx % W
    y = tf.cast(y, tf.float32) / tf.cast(H, tf.float32)
    x = tf.cast(x, tf.float32) / tf.cast(W, tf.float32)
    coords = tf.stack([x, y], axis=-1)  # (batch, J, 2)
    return coords

# Evaluation with multiple PCK thresholds and visualizations
thresholds = [0.2, 0.3, 0.5]
# Initialize accumulators
pck_sums = {t: 0.0 for t in thresholds}

# We'll also capture one batch for visual output
visual_batch = None

for batch in test_gen:
    images, targets = batch
    preds = model(images, training=False)
    # Heatmaps are first 16 channels
    target_heatmaps = targets[..., :16]
    # Compute loss on heatmaps
    batch_loss = loss_fn(target_heatmaps, preds).numpy()
    total_loss += batch_loss
    # Convert to joint coordinates
    true_coords = heatmaps_to_coords(target_heatmaps)
    pred_coords = heatmaps_to_coords(preds)
    # Accumulate PCK for each threshold
    for t in thresholds:
        pck_sums[t] += compute_pck(true_coords, pred_coords, threshold=t).numpy()
    # Store first batch for visualization
    if visual_batch is None:
        visual_batch = (images, target_heatmaps, preds)
    num_batches += 1

# Average metrics
avg_loss = total_loss / num_batches if num_batches else None
results = {'test_loss_mse': float(avg_loss) if avg_loss is not None else None}
for t in thresholds:
    results[f'test_pck@{t}'] = float(pck_sums[t] / num_batches) if num_batches else None

# Save results
os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
with open(RESULTS_JSON, 'w') as f:
    json.dump(results, f, indent=2)
print('Evaluation completed. Results saved to', RESULTS_JSON)
print(json.dumps(results, indent=2))

# Visualization of a few samples from the stored batch
if visual_batch is not None:
    img_batch, heat_batch, pred_batch = visual_batch
    # Convert images back to [0,1] range for display
    imgs = (img_batch.numpy() + 1.0) / 2.0
    true_coords_vis = heatmaps_to_coords(heat_batch).numpy()
    pred_coords_vis = heatmaps_to_coords(pred_batch).numpy()
    import matplotlib.pyplot as plt
    for i in range(min(5, imgs.shape[0])):
        plt.figure(figsize=(4,4))
        plt.imshow(imgs[i])
        plt.scatter(true_coords_vis[i,:,0]*256, true_coords_vis[i,:,1]*256, c='g', label='True')
        plt.scatter(pred_coords_vis[i,:,0]*256, pred_coords_vis[i,:,1]*256, c='r', marker='x', label='Pred')
        plt.axis('off')
        plt.legend()
        out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../visualizations'))
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'sample_{i}.png')
        plt.savefig(out_path, bbox_inches='tight')
        plt.close()
        print('Saved visualization', out_path)

avg_loss = total_loss / num_batches if num_batches else None
avg_pck = total_pck / num_batches if num_batches else None

results = {
    'test_loss_mse': float(avg_loss) if avg_loss is not None else None,
    'test_pck@0.5': float(avg_pck) if avg_pck is not None else None,
}

# Save results
os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
with open(RESULTS_JSON, 'w') as f:
    json.dump(results, f, indent=2)

print('Evaluation completed. Results saved to', RESULTS_JSON)
print(json.dumps(results, indent=2))
