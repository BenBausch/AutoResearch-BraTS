"""
Autoresearch-BraTS training script. Single-GPU, single-file.
3D U-Net with deep supervision for brain tumor segmentation.
Usage: uv run train.py
"""

import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import gc
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import (
    TIME_BUDGET,
    NUM_CLASSES,
    INPUT_CHANNELS,
    DEFAULT_PATCH_SIZE,
    make_dataloader,
    evaluate_dice,
)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Model architecture
DEPTH = 4  # encoder/decoder depth (4 = 4 down, 4 up)
BASE_CHANNELS = 32  # channels in first encoder block
CHANNEL_MULT = [1, 2, 4, 8]  # channel multiplier at each depth
USE_ATTENTION = False  # whether to use attention in bottleneck
NORM_TYPE = "instance"  # "instance", "batch", or "group"
ACTIVATION = "leaky_relu"  # "leaky_relu", "relu", "gelu", "silu"
DROPOUT = 0.0  # dropout probability

# Deep supervision
USE_DEEP_SUPERVISION = True  # whether to use deep supervision
DS_WEIGHTS = [
    0.125,
    0.25,
    0.5,
    1.0,
]  # weights for deep supervision outputs (last is main)

# Training patch size
TRAIN_PATCH_SIZE = (128, 128, 128)

# Optimization
BATCH_SIZE = 2  # per-device batch size (reduce if OOM)
GRAD_ACCUM_STEPS = 1  # gradient accumulation steps
LEARNING_RATE = 1e-3  # initial learning rate
OPTIMIZER = "AdamW"  # "AdamW", "Adam", "SGD"
WEIGHT_DECAY = 1e-5  # weight decay
ADAM_BETAS = (0.9, 0.999)  # Adam beta parameters
GRAD_CLIP = 1.0  # gradient clipping (0 to disable)

# Loss function
LOSS_FN = "DiceCE"  # "DiceCE", "Dice", "CE", "Focal"
DICE_WEIGHT = 1.0  # weight for Dice in combined loss
CE_WEIGHT = 1.0  # weight for CE in combined loss

# Learning rate schedule
WARMUP_RATIO = 0.1  # fraction of time for LR warmup
WARMDOWN_RATIO = 0.3  # fraction of time for LR cooldown

# Augmentation config (passed to dataloader)
AUGMENT_CONFIG = {
    "flip_prob": 0.5,
    "rotate_prob": 0.5,
    "intensity_shift": 0.1,
    "intensity_scale": 0.1,
    "elastic_deform": False,
}

# ---------------------------------------------------------------------------
# Model Components
# ---------------------------------------------------------------------------


def get_norm(norm_type, channels):
    """Get normalization layer."""
    if norm_type == "instance":
        return nn.InstanceNorm3d(channels, affine=True)
    elif norm_type == "batch":
        return nn.BatchNorm3d(channels)
    elif norm_type == "group":
        num_groups = min(32, channels)
        # Ensure channels is divisible by num_groups
        while channels % num_groups != 0:
            num_groups -= 1
        return nn.GroupNorm(num_groups, channels)
    raise ValueError(f"Unknown norm type: {norm_type}")


def get_activation(activation):
    """Get activation function."""
    if activation == "leaky_relu":
        return nn.LeakyReLU(0.01, inplace=True)
    elif activation == "relu":
        return nn.ReLU(inplace=True)
    elif activation == "gelu":
        return nn.GELU()
    elif activation == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unknown activation: {activation}")


class ConvBlock(nn.Module):
    """Double convolution block: Conv3D -> Norm -> Act -> Conv3D -> Norm -> Act"""

    def __init__(self, in_ch, out_ch, norm_type, activation, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = get_norm(norm_type, out_ch)
        self.act1 = get_activation(activation)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = get_norm(norm_type, out_ch)
        self.act2 = get_activation(activation)
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.dropout(x)
        x = self.act2(self.norm2(self.conv2(x)))
        return x


class DownBlock(nn.Module):
    """Encoder block: MaxPool -> ConvBlock"""

    def __init__(self, in_ch, out_ch, norm_type, activation, dropout):
        super().__init__()
        self.pool = nn.MaxPool3d(2)
        self.conv = ConvBlock(in_ch, out_ch, norm_type, activation, dropout)

    def forward(self, x):
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """Decoder block: Upsample -> Concat -> ConvBlock"""

    def __init__(self, in_ch, skip_ch, out_ch, norm_type, activation, dropout):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(
            in_ch // 2 + skip_ch, out_ch, norm_type, activation, dropout
        )

    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatch from odd dimensions
        if x.shape[2:] != skip.shape[2:]:
            # Pad x to match skip
            diff_d = skip.shape[2] - x.shape[2]
            diff_h = skip.shape[3] - x.shape[3]
            diff_w = skip.shape[4] - x.shape[4]
            x = F.pad(x, [0, diff_w, 0, diff_h, 0, diff_d])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AttentionBlock(nn.Module):
    """Simple 3D self-attention block."""

    def __init__(self, channels, num_heads=8):
        super().__init__()
        self.norm = get_norm("group", channels)
        self.attention = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x):
        B, C, D, H, W = x.shape
        # Flatten spatial dims
        x_flat = x.view(B, C, -1).permute(0, 2, 1)  # (B, D*H*W, C)
        x_norm = self.norm(x.view(B, C, -1)).permute(0, 2, 1)
        attn_out, _ = self.attention(x_norm, x_norm, x_norm)
        attn_out = attn_out.permute(0, 2, 1).view(B, C, D, H, W)
        return x + attn_out


# ---------------------------------------------------------------------------
# 3D U-Net Model
# ---------------------------------------------------------------------------


@dataclass
class UNet3DConfig:
    in_channels: int = 4
    out_channels: int = 4
    depth: int = 4
    base_channels: int = 32
    channel_mult: tuple = (1, 2, 4, 8)
    use_attention: bool = False
    norm_type: str = "instance"
    activation: str = "leaky_relu"
    dropout: float = 0.0
    use_deep_supervision: bool = True


class UNet3D(nn.Module):
    """3D U-Net for volumetric segmentation with optional deep supervision."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Compute channel sizes at each depth
        self.channels = [
            config.base_channels * m for m in config.channel_mult[: config.depth]
        ]

        # Initial convolution
        self.inc = ConvBlock(
            config.in_channels,
            self.channels[0],
            config.norm_type,
            config.activation,
            config.dropout,
        )

        # Encoder path
        self.encoders = nn.ModuleList()
        for i in range(config.depth - 1):
            self.encoders.append(
                DownBlock(
                    self.channels[i],
                    self.channels[i + 1],
                    config.norm_type,
                    config.activation,
                    config.dropout,
                )
            )

        # Bottleneck
        bottleneck_ch = self.channels[-1] * 2
        self.bottleneck = ConvBlock(
            self.channels[-1],
            bottleneck_ch,
            config.norm_type,
            config.activation,
            config.dropout,
        )

        # Optional attention in bottleneck
        if config.use_attention:
            self.attention = AttentionBlock(bottleneck_ch, num_heads=8)
        else:
            self.attention = None

        # Decoder path
        self.decoders = nn.ModuleList()
        decoder_in_channels = bottleneck_ch
        for i in range(config.depth - 1):
            skip_ch = self.channels[-(i + 1)]  # Reverse order
            out_ch = (
                self.channels[-(i + 2)] if i < config.depth - 2 else self.channels[0]
            )
            self.decoders.append(
                UpBlock(
                    decoder_in_channels,
                    skip_ch,
                    out_ch,
                    config.norm_type,
                    config.activation,
                    config.dropout,
                )
            )
            decoder_in_channels = out_ch

        # Output convolution
        self.outc = nn.Conv3d(self.channels[0], config.out_channels, kernel_size=1)

        # Deep supervision heads (one for each decoder level except the last)
        if config.use_deep_supervision:
            self.ds_heads = nn.ModuleList()
            decoder_out_channels = []
            ch = bottleneck_ch
            for i in range(config.depth - 1):
                out_ch = (
                    self.channels[-(i + 2)]
                    if i < config.depth - 2
                    else self.channels[0]
                )
                decoder_out_channels.append(out_ch)
                ch = out_ch

            # Create heads for all but the last decoder (which uses outc)
            for i, ch in enumerate(decoder_out_channels[:-1]):
                self.ds_heads.append(nn.Conv3d(ch, config.out_channels, kernel_size=1))
        else:
            self.ds_heads = None

    def forward(self, x):
        input_shape = x.shape[2:]  # (D, H, W)

        # Encoder path - collect skip connections
        skips = []
        x = self.inc(x)
        skips.append(x)

        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Attention (if enabled)
        if self.attention is not None:
            x = self.attention(x)

        # Decoder path with deep supervision outputs
        ds_outputs = []
        # skips = [inc_out, enc0_out, enc1_out, enc2_out] for depth=4
        # We need [enc2_out, enc1_out, enc0_out, inc_out] for the decoder
        # But we have depth-1=3 decoders, so we need [enc2_out, enc1_out, enc0_out]
        # skips[-1] is enc2_out (last encoder), we go backwards excluding inc_out for last decoder
        skips = skips[::-1]  # Reverse: [enc2_out, enc1_out, enc0_out, inc_out]

        for i, (decoder, skip) in enumerate(zip(self.decoders, skips)):
            x = decoder(x, skip)

            # Deep supervision output (not for the last decoder)
            if self.ds_heads is not None and i < len(self.ds_heads):
                ds_out = self.ds_heads[i](x)
                # Upsample to original resolution
                ds_out = F.interpolate(
                    ds_out, size=input_shape, mode="trilinear", align_corners=False
                )
                ds_outputs.append(ds_out)

        # Final output
        output = self.outc(x)

        # Ensure output matches input spatial dimensions
        if output.shape[2:] != input_shape:
            output = F.interpolate(
                output, size=input_shape, mode="trilinear", align_corners=False
            )

        if self.training and self.config.use_deep_supervision and len(ds_outputs) > 0:
            return output, ds_outputs

        return output

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------


class DiceLoss(nn.Module):
    """Soft Dice loss for multi-class segmentation."""

    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits: (B, C, D, H, W)
        # targets: (B, D, H, W) with class indices
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        # One-hot encode targets
        targets_onehot = F.one_hot(targets, num_classes=num_classes)
        targets_onehot = targets_onehot.permute(0, 4, 1, 2, 3).float()

        # Compute Dice per class
        intersection = (probs * targets_onehot).sum(dim=(2, 3, 4))
        union = probs.sum(dim=(2, 3, 4)) + targets_onehot.sum(dim=(2, 3, 4))

        dice = (2 * intersection + self.smooth) / (union + self.smooth)

        # Average over classes and batch
        return 1 - dice.mean()


class DiceCELoss(nn.Module):
    """Combined Dice + Cross-Entropy loss."""

    def __init__(self, dice_weight=1.0, ce_weight=1.0, smooth=1e-5):
        super().__init__()
        self.dice = DiceLoss(smooth)
        self.ce = nn.CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits, targets):
        dice_loss = self.dice(logits, targets)
        ce_loss = self.ce(logits, targets)
        return self.dice_weight * dice_loss + self.ce_weight * ce_loss


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def get_loss_fn(loss_name, dice_weight=1.0, ce_weight=1.0):
    """Get loss function by name."""
    if loss_name == "Dice":
        return DiceLoss()
    elif loss_name == "CE":
        return nn.CrossEntropyLoss()
    elif loss_name == "DiceCE":
        return DiceCELoss(dice_weight, ce_weight)
    elif loss_name == "Focal":
        return FocalLoss()
    raise ValueError(f"Unknown loss: {loss_name}")


def compute_loss_with_deep_supervision(outputs, targets, loss_fn, ds_weights):
    """Compute loss with deep supervision."""
    if isinstance(outputs, tuple):
        main_output, ds_outputs = outputs

        # Main output loss (last weight)
        total_loss = ds_weights[-1] * loss_fn(main_output, targets)

        # Deep supervision losses
        for i, ds_out in enumerate(ds_outputs):
            if i < len(ds_weights) - 1:
                total_loss = total_loss + ds_weights[i] * loss_fn(ds_out, targets)

        return total_loss
    else:
        return loss_fn(outputs, targets)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)

# Device detection (CUDA or MPS)
if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda")
    use_amp = True
    print(f"Device: {device} ({torch.cuda.get_device_name()})")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
    # MPS has limited autocast support
    autocast_ctx = nullcontext()
    scaler = None
    use_amp = False
    print(f"Device: {device} (Apple Silicon)")
else:
    device = torch.device("cpu")
    autocast_ctx = nullcontext()
    scaler = None
    use_amp = False
    print(f"Device: {device}")

# Build model config
config = UNet3DConfig(
    in_channels=INPUT_CHANNELS,
    out_channels=NUM_CLASSES,
    depth=DEPTH,
    base_channels=BASE_CHANNELS,
    channel_mult=tuple(CHANNEL_MULT[:DEPTH]),
    use_attention=USE_ATTENTION,
    norm_type=NORM_TYPE,
    activation=ACTIVATION,
    dropout=DROPOUT,
    use_deep_supervision=USE_DEEP_SUPERVISION,
)
print(f"Model config: {asdict(config)}")

# Create model
model = UNet3D(config).to(device)
num_params = model.count_parameters()
print(f"Parameters: {num_params:,} ({num_params / 1e6:.2f}M)")

# Optimizer
if OPTIMIZER == "AdamW":
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=ADAM_BETAS,
    )
elif OPTIMIZER == "Adam":
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=ADAM_BETAS)
elif OPTIMIZER == "SGD":
    optimizer = torch.optim.SGD(
        model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY
    )
else:
    raise ValueError(f"Unknown optimizer: {OPTIMIZER}")

# Loss function
loss_fn = get_loss_fn(LOSS_FN, DICE_WEIGHT, CE_WEIGHT)

# Compile model (PyTorch 2.0+)
if hasattr(torch, "compile") and device.type == "cuda":
    print("Compiling model...")
    model = torch.compile(model, dynamic=False)

# Dataloader
print("Creating dataloader...")
train_loader = make_dataloader(
    "train", BATCH_SIZE, TRAIN_PATCH_SIZE, AUGMENT_CONFIG, num_workers=4
)

print(f"Time budget: {TIME_BUDGET}s")
print(f"Batch size: {BATCH_SIZE}")
print(f"Patch size: {TRAIN_PATCH_SIZE}")
print(f"Gradient accumulation: {GRAD_ACCUM_STEPS}")
print(f"Loss function: {LOSS_FN}")
print(f"Deep supervision: {USE_DEEP_SUPERVISION}")
print()

# ---------------------------------------------------------------------------
# LR Schedule
# ---------------------------------------------------------------------------


def get_lr_multiplier(progress):
    """Warmup + constant + cooldown schedule."""
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown_progress = (progress - (1.0 - WARMDOWN_RATIO)) / WARMDOWN_RATIO
        return 1.0 - cooldown_progress


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

print("Starting training...")
t_start_training = time.time()
total_training_time = 0
step = 0
smooth_loss = 0

# Prefetch first batch
x, y = next(train_loader)

model.train()

while True:
    t0 = time.time()

    optimizer.zero_grad()
    accumulated_loss = 0.0

    for micro_step in range(GRAD_ACCUM_STEPS):
        x, y = x.to(device), y.to(device)

        with autocast_ctx:
            outputs = model(x)

            if USE_DEEP_SUPERVISION:
                loss = compute_loss_with_deep_supervision(
                    outputs, y, loss_fn, DS_WEIGHTS
                )
            else:
                loss = loss_fn(outputs, y)

        loss_value = loss.detach()
        accumulated_loss += loss_value.item()

        loss = loss / GRAD_ACCUM_STEPS

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Prefetch next batch
        x, y = next(train_loader)

    # Gradient clipping
    if GRAD_CLIP > 0:
        if use_amp and scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

    # Optimizer step
    if use_amp and scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    # Update LR
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lr_mult = get_lr_multiplier(progress)
    current_lr = LEARNING_RATE * lr_mult
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    # Timing
    if device.type == "cuda":
        torch.cuda.synchronize()

    t1 = time.time()
    dt = t1 - t0

    # Skip initial steps for timing (compilation overhead)
    if step > 5:
        total_training_time += dt

    # Fast fail - detect exploding loss
    avg_loss = accumulated_loss / GRAD_ACCUM_STEPS
    if math.isnan(avg_loss) or avg_loss > 100:
        print(f"\nFAIL: Loss exploded at step {step} (loss={avg_loss:.4f})")
        exit(1)

    # Exponential moving average of loss
    ema_beta = 0.95
    smooth_loss = ema_beta * smooth_loss + (1 - ema_beta) * avg_loss
    debiased_loss = smooth_loss / (1 - ema_beta ** (step + 1))

    # Progress info
    pct_done = 100 * progress
    remaining = max(0, TIME_BUDGET - total_training_time)
    samples_per_sec = BATCH_SIZE * GRAD_ACCUM_STEPS / dt

    print(
        f"\rstep {step:05d} ({pct_done:5.1f}%) | loss: {debiased_loss:.4f} | "
        f"lr: {lr_mult:.3f} | dt: {dt * 1000:6.0f}ms | "
        f"samples/s: {samples_per_sec:.1f} | remaining: {remaining:5.0f}s    ",
        end="",
        flush=True,
    )

    # GC management (Python's GC can cause stalls)
    if step == 0:
        gc.collect()
        gc.disable()

    step += 1

    # Time's up - stop after warmup steps (to exclude compilation time)
    if step > 5 and total_training_time >= TIME_BUDGET:
        break

print()  # newline after \r progress line

total_samples = step * BATCH_SIZE * GRAD_ACCUM_STEPS

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

print("Evaluating on validation set...")
model.eval()

with autocast_ctx:
    dice_results = evaluate_dice(model, BATCH_SIZE, TRAIN_PATCH_SIZE, device)

val_dice = dice_results["mean"]
val_dice_wt = dice_results["WT"]
val_dice_tc = dice_results["TC"]
val_dice_et = dice_results["ET"]

# ---------------------------------------------------------------------------
# Final Summary
# ---------------------------------------------------------------------------

t_end = time.time()

if device.type == "cuda":
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
else:
    # Rough estimate for non-CUDA devices
    peak_vram_mb = (
        num_params * 4 / 1024 / 1024 * 4
    )  # params * 4 bytes * ~4x for gradients/optimizer

print("---")
print(f"val_dice:         {val_dice:.6f}")
print(f"val_dice_wt:      {val_dice_wt:.6f}")
print(f"val_dice_tc:      {val_dice_tc:.6f}")
print(f"val_dice_et:      {val_dice_et:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"total_samples:    {total_samples}")
print(f"num_steps:        {step}")
print(f"num_params_M:     {num_params / 1e6:.1f}")
print(f"depth:            {DEPTH}")
