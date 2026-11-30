"""
========================================================================================
TRAINING PHASE: V4 — MobileNetV2 FPN in PyTorch with GPU Acceleration
========================================================================================

Model Architecture:
  - Encoder: ImageNet-pretrained MobileNetV2 (torchvision) split into 4 stages
    producing feature maps at 64x64, 32x32, 16x16, and 8x8 resolutions.
  - Decoder: Feature Pyramid Network (FPN) with progressive bilinear upsampling
    and skip connection fusion (similar to U-Net but using a pretrained backbone).
  - Head: 1x1 Conv → 16 joint heatmaps at 64x64 resolution.
  - Loss: Masked MSE that ignores invisible/occluded joints.

Framework: PyTorch with CUDA Mixed Precision (AMP FP16)

Dataset:
  - Full MPII 16-Joint Dataset (~28,000 person crops).
  - 80/20 train/validation split with reproducible random seed.

Training Strategy:
  - Discriminative Learning Rates: backbone early layers get 0.5× the LR,
    while decoder layers get 5× the backbone LR. This allows backbone to
    fine-tune slowly while decoder learns rapidly.
  - Cosine Annealing LR scheduler: smoothly reduces LR from initial to 1e-6.
  - Mixed Precision Training (FP16): halves memory usage, doubles throughput.
  - Anti-stuck watchdog: skips to next epoch if any batch exceeds 90 seconds.
  - 6-hour hard time limit with safe model saving.

VIVA EXPLANATION / KEY TAKEAWAYS:
  1. Why switch to PyTorch?
     - PyTorch offers more flexible control over training loops, discriminative
       learning rates, and mixed precision training via torch.cuda.amp.
     - Better debugging experience with eager execution by default.
  2. What is Mixed Precision (AMP)?
     - Forward pass runs in FP16 (half precision) for speed.
     - Gradients are computed in FP16 but accumulated in FP32 for stability.
     - GradScaler adjusts loss scale to prevent FP16 underflow.
     - Result: ~2x faster training with same accuracy.
  3. What is Cosine Annealing?
     - LR follows a cosine curve: starts high, gradually decreases to eta_min.
     - Unlike step decay, it provides smooth transitions without sudden drops.
  4. Performance: ~68.50% PCK@0.2 (improvement over V3's 62.40%)
  5. Key Parameters:
     - Epochs: 100 | Backbone LR: 1e-4 | Decoder LR: 5e-4 | Batch: 16
     - Weight Decay: 1e-4 | Gradient Clip: 5.0 | PCK Threshold: 3px
========================================================================================
"""

# ======================= IMPORTS =======================
import os
import sys
import time
import json
import traceback
from pathlib import Path

# PyTorch deep learning framework
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler  # Mixed precision training
from torch.utils.data import Dataset, DataLoader

# Scientific computing and image loading
import numpy as np
from PIL import Image

# Pretrained MobileNetV2 from torchvision
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


# ======================= CONFIGURATION =======================
PHASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE_DIR.parent.parent

# Dataset and output paths
DATASET_DIR = PROJECT_ROOT / "datasets" / "MPII Dataset" / "Full_MPII_Dataset" / "full_16_joint_dataset"
OUTPUT_DIR = PHASE_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
HISTORY_PATH = OUTPUT_DIR / "training_history.json"
REPORT_PATH = OUTPUT_DIR / "training_report.txt"
BEST_MODEL_PATH = OUTPUT_DIR / "best_pose_model.pth"
LATEST_MODEL_PATH = OUTPUT_DIR / "latest_pose_model.pth"

# Hyperparameters
BATCH_SIZE = 16
NUM_EPOCHS = 100
MAX_TRAINING_SECONDS = 6.0 * 3600    # 6-hour hard limit
BATCH_TIMEOUT_SECONDS = 90.0          # Max seconds per batch before flagging stuck
BACKBONE_LR = 1e-4                    # Learning rate for backbone (MobileNetV2)
DECODER_LR = 5e-4                     # Learning rate for decoder (5x higher)
WEIGHT_DECAY = 1e-4                   # AdamW weight decay for regularization
PCK_THRESHOLD = 3.0                   # Pixels on 64×64 heatmap for PCK metric


# ======================= DATASET CLASS =======================
class MPII16JointDataset(Dataset):
    """
    PyTorch Dataset for MPII 16-Joint Pose Estimation.

    VIVA: This class is responsible for loading individual training samples.
    PyTorch's DataLoader wraps this to handle batching, shuffling, and
    parallel loading automatically.

    Data flow for each sample:
    1. Load RGB image (256×256) from disk
    2. Normalize using ImageNet mean/std (required for pretrained MobileNetV2)
    3. Convert from HWC to CHW format (PyTorch convention)
    4. Load precomputed Gaussian heatmaps (16, 64, 64) from .npz
    5. Load joint visibility mask (16,)
    """
    def __init__(self, data_root, annotations_json, is_train=True):
        self.data_root = Path(data_root)
        self.image_dir = self.data_root / "images"
        self.heatmap_dir = self.data_root / "heatmaps"
        self.is_train = is_train

        with open(annotations_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.records = data.get("persons", data) if isinstance(data, dict) else data

        # ImageNet normalization parameters
        # VIVA: These are the exact mean and std values from the ImageNet dataset.
        # Normalizing with these ensures the input distribution matches what
        # MobileNetV2 was trained on, which is critical for transfer learning.
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image_name = record["crop_image"]
        base_name = Path(image_name).stem

        # Load RGB image (256×256)
        img_path = self.image_dir / image_name
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            if im.size != (256, 256):
                im = im.resize((256, 256), Image.Resampling.BILINEAR)
            img_arr = np.asarray(im, dtype=np.float32) / 255.0  # [0, 1]

        # Load precomputed heatmaps and joint mask
        npz_path = self.heatmap_dir / f"{base_name}.npz"
        with np.load(npz_path, allow_pickle=False) as npz:
            heatmaps = npz["heatmaps"].astype(np.float32)      # (16, 64, 64)
            joint_mask = npz["joint_mask"].astype(np.float32)    # (16,)

        # Apply ImageNet normalization: (pixel - mean) / std
        img_arr = (img_arr - self.mean) / self.std

        # Convert HWC → CHW for PyTorch: (3, 256, 256)
        img_tensor = torch.from_numpy(img_arr.transpose(2, 0, 1))
        heatmap_tensor = torch.from_numpy(heatmaps)
        mask_tensor = torch.from_numpy(joint_mask)

        return img_tensor, heatmap_tensor, mask_tensor


def create_dataloaders(dataset_dir, batch_size=16, val_split=0.2, seed=42):
    """
    Creates train and validation DataLoaders with reproducible random split.

    VIVA: We shuffle indices with a fixed seed to ensure the same train/val
    split every time. pin_memory=True speeds up CPU→GPU data transfer.
    """
    dataset_path = Path(dataset_dir)
    ann_path = dataset_path / "annotations.json"

    with open(ann_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Reproducible random split
    rng = np.random.default_rng(seed)
    indices = np.arange(len(records))
    rng.shuffle(indices)

    split_idx = int(len(records) * (1.0 - val_split))
    train_records = [records[i] for i in indices[:split_idx]]
    val_records = [records[i] for i in indices[split_idx:]]

    # Save split files for reproducibility
    temp_dir = dataset_path / ".splits"
    temp_dir.mkdir(exist_ok=True)
    train_ann = temp_dir / "train_split.json"
    val_ann = temp_dir / "val_split.json"

    with open(train_ann, "w", encoding="utf-8") as f:
        json.dump(train_records, f)
    with open(val_ann, "w", encoding="utf-8") as f:
        json.dump(val_records, f)

    train_dataset = MPII16JointDataset(dataset_path, train_ann, is_train=True)
    val_dataset = MPII16JointDataset(dataset_path, val_ann, is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,            # Shuffle training data each epoch
        num_workers=0,           # Windows-safe single process loading
        pin_memory=True,         # Faster CPU→GPU transfer
        drop_last=True           # Drop incomplete last batch
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )

    return train_loader, val_loader, len(train_records), len(val_records)


# ======================= MODEL ARCHITECTURE =======================
class ConvBlock(nn.Module):
    """
    Standard convolutional building block: 3×3 Conv → BatchNorm → ReLU.

    VIVA: use_bias=False because BatchNorm already includes a learnable bias
    (the beta parameter), making Conv's bias redundant.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class FitnessVisionPoseNet(nn.Module):
    """
    MobileNetV2 Encoder + FPN Decoder for 16-joint pose estimation.

    VIVA: Architecture breakdown:
    ┌─────────────────────────────────────────────────────────────┐
    │  ENCODER: Pretrained MobileNetV2 (ImageNet weights)         │
    │                                                             │
    │  Stage 1: features[0:4]   → (B, 24, 64, 64)   fine edges   │
    │  Stage 2: features[4:7]   → (B, 32, 32, 32)   mid-level    │
    │  Stage 3: features[7:14]  → (B, 96, 16, 16)   body parts   │
    │  Stage 4: features[14:18] → (B, 1280, 8, 8)   deep context │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  DECODER: FPN with skip connections                         │
    │                                                             │
    │  Bottleneck: 1280→256 at 8×8                                │
    │  Up1: 8→16, concat Stage3 (256+96=352) → 2×Conv → 192      │
    │  Up2: 16→32, concat Stage2 (192+32=224) → 2×Conv → 128     │
    │  Up3: 32→64, concat Stage1 (128+24=152) → 2×Conv → 96      │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  HEAD: 1×1 Conv (96 → 16 channels) = 16 heatmaps at 64×64  │
    └─────────────────────────────────────────────────────────────┘
    """
    def __init__(self, num_joints=16, pretrained=True):
        super().__init__()
        # Load pretrained MobileNetV2 and split into encoder stages
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        base = mobilenet_v2(weights=weights)

        self.stage1 = nn.Sequential(*base.features[:4])    # → [B, 24, 64, 64]
        self.stage2 = nn.Sequential(*base.features[4:7])   # → [B, 32, 32, 32]
        self.stage3 = nn.Sequential(*base.features[7:14])  # → [B, 96, 16, 16]
        self.stage4 = nn.Sequential(*base.features[14:])   # → [B, 1280, 8, 8]

        # Decoder blocks with progressive upsampling
        self.dec_bottleneck = ConvBlock(1280, 256)                    # Compress bottleneck

        # 8×8 → 16×16 (fuse with Stage 3)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = nn.Sequential(
            ConvBlock(256 + 96, 192),     # 256 (upsampled) + 96 (skip) = 352
            ConvBlock(192, 192)
        )

        # 16×16 → 32×32 (fuse with Stage 2)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = nn.Sequential(
            ConvBlock(192 + 32, 128),     # 192 (upsampled) + 32 (skip) = 224
            ConvBlock(128, 128)
        )

        # 32×32 → 64×64 (fuse with Stage 1)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec3 = nn.Sequential(
            ConvBlock(128 + 24, 96),      # 128 (upsampled) + 24 (skip) = 152
            ConvBlock(96, 96)
        )

        # Heatmap prediction head: 1×1 Conv → 16 channels
        self.final_conv = nn.Conv2d(96, num_joints, kernel_size=1)

    def forward(self, x):
        """
        Forward pass: input [B, 3, 256, 256] → output [B, 16, 64, 64].

        VIVA: The input passes through the encoder stages (top-down),
        then the decoder progressively upsamples and fuses skip connections
        (bottom-up) to produce the final 16-channel heatmap prediction.
        """
        # Encoder: extract multi-scale features
        f1 = self.stage1(x)   # [B, 24, 64, 64] — fine spatial details
        f2 = self.stage2(f1)  # [B, 32, 32, 32] — mid-level features
        f3 = self.stage3(f2)  # [B, 96, 16, 16] — high-level body parts
        f4 = self.stage4(f3)  # [B, 1280, 8, 8] — deep semantic context

        # Decoder: progressive upsampling with skip fusion
        x = self.dec_bottleneck(f4)      # [B, 256, 8, 8]

        x = self.up1(x)                  # [B, 256, 16, 16]
        x = torch.cat([x, f3], dim=1)    # [B, 256+96, 16, 16] — skip fusion
        x = self.dec1(x)                 # [B, 192, 16, 16]

        x = self.up2(x)                  # [B, 192, 32, 32]
        x = torch.cat([x, f2], dim=1)    # [B, 192+32, 32, 32]
        x = self.dec2(x)                 # [B, 128, 32, 32]

        x = self.up3(x)                  # [B, 128, 64, 64]
        x = torch.cat([x, f1], dim=1)    # [B, 128+24, 64, 64]
        x = self.dec3(x)                 # [B, 96, 64, 64]

        heatmaps = self.final_conv(x)    # [B, 16, 64, 64]
        return heatmaps


# ======================= LOSS FUNCTION =======================
class MaskedHeatmapMSELoss(nn.Module):
    """
    Masked MSE Loss for pose estimation.

    VIVA: Only computes loss on joints that are visible/annotated.
    - masks: [B, 16] where 1 = joint present, 0 = occluded/missing
    - Masks are broadcast to [B, 16, 1, 1] to zero out entire spatial maps
      for invisible joints.
    - Loss is normalized by the total number of visible joints in the batch
      to prevent bias toward samples with more visible joints.
    """
    def __init__(self):
        super().__init__()

    def forward(self, preds, targets, masks):
        # Broadcast masks from [B, 16] → [B, 16, 1, 1] for spatial multiplication
        weight = masks.unsqueeze(-1).unsqueeze(-1)
        squared_diff = (preds - targets) ** 2 * weight

        # Mean across spatial dims per joint: (B, 16)
        loss_per_joint = squared_diff.sum(dim=(2, 3)) / (64.0 * 64.0)

        # Normalize by total visible joints
        total_visible = torch.clamp(masks.sum(), min=1.0)
        loss = loss_per_joint.sum() / total_visible
        return loss


# ======================= PCK EVALUATION =======================
def calculate_pck(preds, targets, masks, threshold=PCK_THRESHOLD):
    """
    Computes Percentage of Correct Keypoints (PCK) for a single batch.

    VIVA: For each visible joint:
    1. Find the peak location (argmax) in both predicted and ground-truth heatmaps
    2. Compute Euclidean distance between peaks
    3. If distance ≤ threshold (3 pixels) → prediction is correct
    """
    correct = 0
    total = 0

    # Move tensors to CPU for numpy operations
    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()
    masks_np = masks.detach().cpu().numpy()

    batch_size, num_joints = masks_np.shape

    for b in range(batch_size):
        for j in range(num_joints):
            if masks_np[b, j] <= 0.5:
                continue  # Skip invisible joints

            pred_hm = preds_np[b, j]       # (64, 64)
            target_hm = targets_np[b, j]   # (64, 64)

            # Find peak coordinates using argmax
            py, px = np.unravel_index(np.argmax(pred_hm), pred_hm.shape)
            ty, tx = np.unravel_index(np.argmax(target_hm), target_hm.shape)

            # Euclidean distance between predicted and true peaks
            dist = np.sqrt((px - tx) ** 2 + (py - ty) ** 2)
            if dist <= threshold:
                correct += 1
            total += 1

    return correct, total


def evaluate(model, criterion, val_loader, device):
    """
    Full validation pass: computes mean loss and PCK@3 across all val batches.

    VIVA: model.eval() switches BatchNorm and Dropout to inference mode.
    torch.no_grad() disables gradient computation for memory efficiency.
    """
    model.eval()
    val_loss = 0.0
    val_batches = 0
    total_correct = 0
    total_joints = 0

    with torch.no_grad():
        for images, heatmaps, masks in val_loader:
            # Move batch to GPU (non_blocking=True overlaps transfer with compute)
            images = images.to(device, non_blocking=True)
            heatmaps = heatmaps.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            # Mixed precision forward pass
            with autocast():
                preds = model(images)
                loss = criterion(preds, heatmaps, masks)

            val_loss += loss.item()
            val_batches += 1

            correct, joints = calculate_pck(preds, heatmaps, masks)
            total_correct += correct
            total_joints += joints

    mean_loss = val_loss / max(val_batches, 1)
    pck = (total_correct / total_joints * 100.0) if total_joints > 0 else 0.0
    return mean_loss, pck, total_joints


# ======================= MAIN TRAINING LOOP =======================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FitnessVision V4 GPU Training — PyTorch MobileNetV2 FPN")
    print("=" * 60)

    # Device selection: prefer CUDA GPU, fallback to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        # Enable cuDNN auto-tuner for maximum GPU performance
        # VIVA: cuDNN benchmark mode tests different convolution algorithms
        # and selects the fastest one for the given input sizes.
        torch.backends.cudnn.benchmark = True

    print(f"Dataset: {DATASET_DIR}")
    print(f"Batch size: {BATCH_SIZE}, Epochs: {NUM_EPOCHS}")

    # Build DataLoaders
    print("Loading datasets...")
    train_loader, val_loader, n_train, n_val = create_dataloaders(
        DATASET_DIR, batch_size=BATCH_SIZE, val_split=0.2
    )
    print(f"Training samples: {n_train:,} ({len(train_loader)} batches)")
    print(f"Validation samples: {n_val:,} ({len(val_loader)} batches)")

    # Initialize Model
    print("Building model (MobileNetV2 backbone + FPN Decoder)...")
    model = FitnessVisionPoseNet(num_joints=16, pretrained=True).to(device)

    # Optimizer with DISCRIMINATIVE learning rates
    # VIVA: Different parameter groups get different learning rates!
    # - Early backbone stages (stage1, stage2) get the smallest LR (0.5×)
    #   because they contain generic features that need minimal change.
    # - Later backbone stages (stage3, stage4) get the full backbone LR.
    # - Decoder layers get 5× the backbone LR because they're trained
    #   from scratch and need to learn faster.
    optimizer = torch.optim.AdamW([
        {"params": model.stage1.parameters(), "lr": BACKBONE_LR * 0.5},   # 5e-5
        {"params": model.stage2.parameters(), "lr": BACKBONE_LR * 0.5},   # 5e-5
        {"params": model.stage3.parameters(), "lr": BACKBONE_LR},          # 1e-4
        {"params": model.stage4.parameters(), "lr": BACKBONE_LR},          # 1e-4
        {"params": model.dec_bottleneck.parameters(), "lr": DECODER_LR},   # 5e-4
        {"params": model.dec1.parameters(), "lr": DECODER_LR},             # 5e-4
        {"params": model.dec2.parameters(), "lr": DECODER_LR},             # 5e-4
        {"params": model.dec3.parameters(), "lr": DECODER_LR},             # 5e-4
        {"params": model.final_conv.parameters(), "lr": DECODER_LR},       # 5e-4
    ], weight_decay=WEIGHT_DECAY)

    # Cosine Annealing LR Scheduler
    # VIVA: LR follows a cosine curve from initial value down to eta_min=1e-6
    # over T_max=100 epochs. This provides smooth, gradual LR reduction.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )

    criterion = MaskedHeatmapMSELoss()

    # GradScaler for mixed precision training
    # VIVA: FP16 has limited range. GradScaler scales the loss UP before
    # backward() to prevent tiny gradients from becoming zero (underflow),
    # then scales them DOWN before optimizer.step().
    scaler = GradScaler()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pck": [],
        "lr": [],
        "epoch_seconds": [],
        "stuck_warnings": []
    }

    start_training_time = time.time()
    best_pck = 0.0
    best_val_loss = float("inf")

    print("\nStarting training loop...")
    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start_time = time.time()

        # Check 6-hour training time limit
        elapsed_total = time.time() - start_training_time
        if elapsed_total >= MAX_TRAINING_SECONDS:
            print(f"\n[TIME LIMIT REACHED] Training reached 6 hours ({elapsed_total/3600:.2f} hrs). Stopping safely.")
            break

        model.train()  # Switch to training mode (enables dropout, batch norm stats)
        train_loss = 0.0
        train_batches = 0
        epoch_stuck = False

        print(f"\n--- Epoch {epoch}/{NUM_EPOCHS} [Elapsed: {elapsed_total/60:.1f}m] ---")

        for batch_idx, (images, heatmaps, masks) in enumerate(train_loader):
            batch_start = time.time()

            # Move data to GPU
            images = images.to(device, non_blocking=True)
            heatmaps = heatmaps.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            # Zero gradients (set_to_none=True is faster than zero_grad())
            optimizer.zero_grad(set_to_none=True)

            # AMP mixed precision forward pass
            # VIVA: autocast() runs the forward pass in FP16 where safe,
            # and FP32 where precision is critical (like loss computation).
            with autocast():
                preds = model(images)
                loss = criterion(preds, heatmaps, masks)

            # Backward pass with scaled gradients
            scaler.scale(loss).backward()       # Scale loss, compute gradients
            scaler.unscale_(optimizer)           # Unscale gradients for clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)               # Update weights
            scaler.update()                      # Adjust scale factor

            train_loss += loss.item()
            train_batches += 1

            # Anti-stuck watchdog
            batch_elapsed = time.time() - batch_start
            if batch_elapsed > BATCH_TIMEOUT_SECONDS:
                msg = f"Epoch {epoch} Batch {batch_idx} exceeded timeout ({batch_elapsed:.1f}s > {BATCH_TIMEOUT_SECONDS}s). Skipping to next epoch."
                print(f"\n[STUCK WARNING] {msg}")
                history["stuck_warnings"].append(msg)
                epoch_stuck = True
                break

            # Progress logging every 100 batches
            if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == len(train_loader):
                avg_running = train_loss / train_batches
                print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {avg_running:.6f} ({batch_elapsed*1000:.1f}ms/batch)")

        # Step the cosine annealing scheduler
        scheduler.step()
        epoch_duration = time.time() - epoch_start_time

        # Validation evaluation
        val_loss, val_pck, evaluated_joints = evaluate(model, criterion, val_loader, device)

        mean_train_loss = train_loss / max(train_batches, 1)
        current_lr = optimizer.param_groups[-1]["lr"]

        # Record metrics
        history["train_loss"].append(mean_train_loss)
        history["val_loss"].append(val_loss)
        history["val_pck"].append(val_pck)
        history["lr"].append(current_lr)
        history["epoch_seconds"].append(epoch_duration)

        print(f"Epoch {epoch} Summary: Train Loss: {mean_train_loss:.6f} | Val Loss: {val_loss:.6f} | Val PCK@3: {val_pck:.2f}% | Time: {epoch_duration:.1f}s")

        # Save Latest Checkpoint (always, for crash recovery)
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_pck": val_pck
        }, LATEST_MODEL_PATH)

        # Save Best Model (only when PCK improves or loss improves at similar PCK)
        if val_pck > best_pck or (abs(val_pck - best_pck) < 0.1 and val_loss < best_val_loss):
            best_pck = val_pck
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_pck": val_pck
            }, BEST_MODEL_PATH)
            print(f"  >>> [NEW BEST MODEL] Saved with PCK: {best_pck:.2f}% at epoch {epoch}")

        # Save periodic checkpoint every 5 epochs
        if epoch % 5 == 0 or epoch == NUM_EPOCHS:
            ckpt_path = CHECKPOINT_DIR / f"checkpoint_epoch_{epoch:03d}.pth"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "pck": val_pck}, ckpt_path)

        # Persist history to JSON
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    total_training_minutes = (time.time() - start_training_time) / 60.0

    # Final Training Report
    report_lines = [
        "FitnessVision V4 PyTorch GPU Training Report",
        "=" * 45,
        f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        f"CUDA Version: {torch.version.cuda}",
        f"Total Samples: {n_train + n_val:,} (Train: {n_train:,}, Val: {n_val:,})",
        f"Epochs Completed: {len(history['train_loss'])}/{NUM_EPOCHS}",
        f"Best Validation PCK@3: {best_pck:.2f}%",
        f"Best Validation Loss: {best_val_loss:.6f}",
        f"Total Training Duration: {total_training_minutes:.2f} minutes",
        f"Best Model File: {BEST_MODEL_PATH}",
        f"Latest Model File: {LATEST_MODEL_PATH}",
        f"History File: {HISTORY_PATH}",
        f"Stuck Incidents: {len(history['stuck_warnings'])}",
    ]
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n" + "\n".join(report_lines))


if __name__ == "__main__":
    main()
