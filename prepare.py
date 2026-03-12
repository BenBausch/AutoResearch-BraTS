"""
One-time data preparation for autoresearch-brats experiments.
Downloads BraTS 2021 data from Kaggle and prepares for training.

Usage:
    python prepare.py                    # full prep (download + preprocess)
    python prepare.py --quick            # quick mode: 20 subjects for testing
    python prepare.py --num-subjects 100 # download specific number of subjects

Data and preprocessed files are stored in the project root directory.

Citations (required for BraTS data usage):
[1] U.Baid, et al., The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor
    Segmentation and Radiogenomic Classification, arXiv:2107.02314, 2021.
[2] B. H. Menze, et al., "The Multimodal Brain Tumor Image Segmentation Benchmark
    (BRATS)", IEEE TMI 34(10), 1993-2024 (2015)
[3] S. Bakas, et al., "Advancing The Cancer Genome Atlas glioma MRI collections
    with expert segmentation labels and radiomic features", Sci Data, 4:170117 (2017)
"""

import os
import sys
import json
import time
import random
import zipfile
import argparse
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import nibabel as nib
from scipy import ndimage
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300  # training time budget in seconds (5 minutes)
EVAL_SAMPLES = 30  # number of validation samples for eval
NUM_CLASSES = 4  # background=0, NCR=1, ED=2, ET=4 -> mapped to 0,1,2,3
INPUT_CHANNELS = 4  # T1, T1ce, T2, FLAIR
DEFAULT_PATCH_SIZE = (128, 128, 128)  # default 3D patch size
VAL_SPLIT = 0.2  # 20% for validation

# BraTS label mapping: original -> consecutive
# Original: 0=background, 1=NCR, 2=ED, 4=ET
# Mapped:   0=background, 1=NCR, 2=ED, 3=ET
LABEL_MAP = {0: 0, 1: 1, 2: 2, 4: 3}

# Tumor regions for Dice evaluation
# WT (Whole Tumor): all tumor labels (1, 2, 3 in our mapping)
# TC (Tumor Core): NCR + ET (1, 3 in our mapping)
# ET (Enhancing Tumor): ET only (3 in our mapping)
TUMOR_REGIONS = {
    "WT": [1, 2, 3],  # Whole Tumor
    "TC": [1, 3],  # Tumor Core
    "ET": [3],  # Enhancing Tumor
}

# MRI modality suffixes in BraTS data
MODALITIES = ["t1", "t1ce", "t2", "flair"]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Project root directory (where this file is located)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed")
SPLIT_FILE = os.path.join(PROJECT_ROOT, "splits.json")
KAGGLE_DATASET = "dschettler8845/brats-2021-task1"

# ---------------------------------------------------------------------------
# Data Download
# ---------------------------------------------------------------------------


def check_kaggle_credentials():
    """Check if Kaggle API credentials are set up using any supported method."""
    # Option 1: Environment variable (recommended)
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True

    # Option 2: Token file
    access_token = os.path.expanduser("~/.kaggle/access_token")
    if os.path.exists(access_token):
        return True

    # Option 3: Legacy credentials file
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(kaggle_json):
        return True

    print("ERROR: Kaggle credentials not found!")
    print()
    print("To authenticate with Kaggle, use one of these methods:")
    print()
    print("Option 1: Environment variable (recommended)")
    print("  1. Go to https://www.kaggle.com/settings")
    print("  2. Click 'Generate New Token' under API section")
    print("  3. Copy the token and run:")
    print("     export KAGGLE_API_TOKEN=<your_token>")
    print()
    print("Option 2: Token file")
    print("  1. Get your token from https://www.kaggle.com/settings")
    print("  2. Save it to ~/.kaggle/access_token:")
    print("     mkdir -p ~/.kaggle")
    print("     echo '<your_token>' > ~/.kaggle/access_token")
    print("     chmod 600 ~/.kaggle/access_token")
    print()
    print("Option 3: Legacy credentials file")
    print("  1. Go to https://www.kaggle.com/settings")
    print("  2. Under 'Legacy API Credentials', click 'Create Legacy API Key'")
    print("  3. Save kaggle.json to ~/.kaggle/kaggle.json")
    print("     chmod 600 ~/.kaggle/kaggle.json")
    print()
    return False


def extract_tar_file(tar_path, extract_dir):
    """Extract a tar file to the specified directory."""
    import tarfile

    print(f"  Extracting {os.path.basename(tar_path)}...")
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=extract_dir)
    return True


def download_data():
    """
    Download BraTS 2021 data from Kaggle.

    Dataset structure after extraction:
    BraTS2021_Training_Data/
    +-- BraTS2021_00000/
    |   +-- BraTS2021_00000_flair.nii.gz
    |   +-- BraTS2021_00000_t1.nii.gz
    |   +-- BraTS2021_00000_t1ce.nii.gz
    |   +-- BraTS2021_00000_t2.nii.gz
    |   +-- BraTS2021_00000_seg.nii.gz
    +-- BraTS2021_00001/
    |   +-- ...
    +-- ...

    Total: 1251 training subjects, ~13.4GB
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    # Check if already downloaded and extracted
    extracted_marker = os.path.join(DATA_DIR, ".extracted")
    training_data_dir = os.path.join(DATA_DIR, "BraTS2021_Training_Data")

    if os.path.exists(extracted_marker):
        # Verify there are actually subjects - check both possible locations
        subjects_in_subdir = []
        subjects_in_root = []

        if os.path.exists(training_data_dir):
            subjects_in_subdir = [
                d
                for d in os.listdir(training_data_dir)
                if d.startswith("BraTS")
                and os.path.isdir(os.path.join(training_data_dir, d))
            ]

        subjects_in_root = [
            d
            for d in os.listdir(DATA_DIR)
            if d.startswith("BraTS") and os.path.isdir(os.path.join(DATA_DIR, d))
        ]

        total_subjects = len(subjects_in_subdir) + len(subjects_in_root)

        if total_subjects > 0:
            print(f"Data already downloaded and extracted at {DATA_DIR}")
            print(f"Found {total_subjects} subjects")
            return True
        else:
            print("Extraction marker exists but no subjects found. Re-extracting...")
            os.remove(extracted_marker)

    # Check if tar file already exists (downloaded but not extracted)
    main_tar = os.path.join(DATA_DIR, "BraTS2021_Training_Data.tar")

    # Only need credentials if we need to download
    if not os.path.exists(main_tar):
        if not check_kaggle_credentials():
            return False
        # Download using kaggle CLI
        print(f"Downloading BraTS 2021 dataset from Kaggle...")
        print(f"This is approximately 13.4GB and may take a while.")
        print()

        try:
            subprocess.run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    "-d",
                    KAGGLE_DATASET,
                    "-p",
                    DATA_DIR,
                ],
                check=True,
            )
        except subprocess.CalledProcessError as e:
            print(f"ERROR: Kaggle download failed: {e}")
            return False
        except FileNotFoundError:
            print("ERROR: kaggle CLI not found. Install with: pip install kaggle")
            return False
    else:
        print(f"Found existing download: {main_tar}")

    # Extract tar files
    print("Extracting downloaded files...")

    # Find all tar files and extract them
    tar_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".tar")]
    for tar_file in sorted(tar_files):
        tar_path = os.path.join(DATA_DIR, tar_file)
        try:
            extract_tar_file(tar_path, DATA_DIR)
        except Exception as e:
            print(f"ERROR: Failed to extract {tar_file}: {e}")
            return False

    # Verify extraction
    # Verify extraction - check for subject directories in either location
    # Some versions extract to BraTS2021_Training_Data/, others directly to data/
    subjects_in_subdir = []
    subjects_in_root = []

    if os.path.exists(training_data_dir):
        subjects_in_subdir = [
            d
            for d in os.listdir(training_data_dir)
            if d.startswith("BraTS")
            and os.path.isdir(os.path.join(training_data_dir, d))
        ]

    subjects_in_root = [
        d
        for d in os.listdir(DATA_DIR)
        if d.startswith("BraTS") and os.path.isdir(os.path.join(DATA_DIR, d))
    ]

    total_subjects = len(subjects_in_subdir) + len(subjects_in_root)

    if total_subjects == 0:
        print(f"ERROR: No subject directories found after extraction")
        return False

    # Mark as extracted
    Path(extracted_marker).touch()
    print(f"Data downloaded and extracted to {DATA_DIR}")
    print(f"Found {total_subjects} subjects")
    return True


def get_subject_dirs(data_dir=None):
    """Get list of subject directories."""
    if data_dir is None:
        data_dir = DATA_DIR

    # BraTS 2021 structure: data_dir/BraTS2021_Training_Data/BraTS2021_XXXXX/
    training_dir = os.path.join(data_dir, "BraTS2021_Training_Data")
    if not os.path.exists(training_dir):
        # Try direct structure
        training_dir = data_dir

    subjects = []
    for name in sorted(os.listdir(training_dir)):
        subject_path = os.path.join(training_dir, name)
        if os.path.isdir(subject_path) and name.startswith("BraTS"):
            subjects.append(subject_path)

    return subjects


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def load_nifti(filepath):
    """Load a NIfTI file and return numpy array."""
    img = nib.load(filepath)
    data = img.get_fdata().astype(np.float32)
    return data


def normalize_intensity(volume, mask=None):
    """
    Z-score normalize intensity within the brain mask.

    Args:
        volume: 3D numpy array
        mask: optional binary mask (if None, uses non-zero voxels)

    Returns:
        Normalized volume (zero mean, unit std within mask)
    """
    if mask is None:
        mask = volume > 0

    if mask.sum() == 0:
        return volume

    mean_val = volume[mask].mean()
    std_val = volume[mask].std()

    if std_val < 1e-8:
        return volume - mean_val

    normalized = (volume - mean_val) / std_val
    # Keep background as zero
    normalized = normalized * mask
    return normalized


def get_bounding_box(mask, padding=8):
    """
    Get bounding box of non-zero region with padding.

    Args:
        mask: binary 3D mask
        padding: voxels to add on each side

    Returns:
        Tuple of slices (d_slice, h_slice, w_slice)
    """
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return (
            slice(0, mask.shape[0]),
            slice(0, mask.shape[1]),
            slice(0, mask.shape[2]),
        )

    d_min, d_max = coords[0].min(), coords[0].max()
    h_min, h_max = coords[1].min(), coords[1].max()
    w_min, w_max = coords[2].min(), coords[2].max()

    # Add padding
    d_min = max(0, d_min - padding)
    d_max = min(mask.shape[0], d_max + padding + 1)
    h_min = max(0, h_min - padding)
    h_max = min(mask.shape[1], h_max + padding + 1)
    w_min = max(0, w_min - padding)
    w_max = min(mask.shape[2], w_max + padding + 1)

    return (slice(d_min, d_max), slice(h_min, h_max), slice(w_min, w_max))


def preprocess_subject(subject_dir, output_dir):
    """
    Preprocess a single BraTS subject.

    Steps:
    1. Load all 4 modalities + segmentation
    2. Create brain mask from any non-zero modality
    3. Z-score normalize each modality within brain mask
    4. Crop to non-zero bounding box with padding
    5. Remap segmentation labels (4 -> 3)
    6. Save as numpy arrays

    Output files:
    - {subject_id}_data.npy: shape (4, D, H, W) float32
    - {subject_id}_seg.npy: shape (D, H, W) uint8
    - {subject_id}_meta.json: original shape, crop coords
    """
    subject_id = os.path.basename(subject_dir)

    # Output paths
    data_path = os.path.join(output_dir, f"{subject_id}_data.npy")
    seg_path = os.path.join(output_dir, f"{subject_id}_seg.npy")
    meta_path = os.path.join(output_dir, f"{subject_id}_meta.json")

    # Skip if already processed
    if os.path.exists(data_path) and os.path.exists(seg_path):
        return subject_id

    # Load all modalities
    volumes = []
    for mod in MODALITIES:
        filepath = os.path.join(subject_dir, f"{subject_id}_{mod}.nii.gz")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing modality file: {filepath}")
        volumes.append(load_nifti(filepath))

    # Load segmentation
    seg_filepath = os.path.join(subject_dir, f"{subject_id}_seg.nii.gz")
    seg = load_nifti(seg_filepath).astype(np.uint8)

    # Create brain mask (union of all non-zero voxels)
    brain_mask = np.zeros_like(volumes[0], dtype=bool)
    for vol in volumes:
        brain_mask |= vol > 0

    # Normalize each modality
    normalized = []
    for vol in volumes:
        normalized.append(normalize_intensity(vol, brain_mask))

    # Stack modalities: (4, D, H, W)
    data = np.stack(normalized, axis=0)

    # Get bounding box and crop
    bbox = get_bounding_box(brain_mask, padding=8)
    data_cropped = data[:, bbox[0], bbox[1], bbox[2]]
    seg_cropped = seg[bbox[0], bbox[1], bbox[2]]

    # Remap labels: 0->0, 1->1, 2->2, 4->3
    seg_remapped = np.zeros_like(seg_cropped)
    for orig, new in LABEL_MAP.items():
        seg_remapped[seg_cropped == orig] = new

    # Save
    os.makedirs(output_dir, exist_ok=True)
    np.save(data_path, data_cropped.astype(np.float32))
    np.save(seg_path, seg_remapped.astype(np.uint8))

    # Save metadata (convert numpy int64 to Python int for JSON serialization)
    meta = {
        "original_shape": [int(x) for x in volumes[0].shape],
        "cropped_shape": [int(x) for x in data_cropped.shape[1:]],
        "bbox": [
            [int(bbox[0].start), int(bbox[0].stop)],
            [int(bbox[1].start), int(bbox[1].stop)],
            [int(bbox[2].start), int(bbox[2].stop)],
        ],
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    return subject_id


def preprocess_all(subject_dirs, num_workers=4):
    """Preprocess all subjects in parallel."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    processed = []
    failed = []

    print(f"Preprocessing {len(subject_dirs)} subjects...")

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(preprocess_subject, subj_dir, PROCESSED_DIR): subj_dir
            for subj_dir in subject_dirs
        }

        for future in tqdm(as_completed(futures), total=len(futures)):
            subj_dir = futures[future]
            try:
                subject_id = future.result()
                processed.append(subject_id)
            except Exception as e:
                print(f"\nError processing {subj_dir}: {e}")
                failed.append(subj_dir)

    print(f"Successfully preprocessed {len(processed)} subjects")
    if failed:
        print(f"Failed to process {len(failed)} subjects")

    return processed


def create_splits(subject_ids, val_ratio=VAL_SPLIT, seed=42):
    """Create train/val splits and save to file."""
    random.seed(seed)
    shuffled = subject_ids.copy()
    random.shuffle(shuffled)

    n_val = int(len(shuffled) * val_ratio)
    val_ids = shuffled[:n_val]
    train_ids = shuffled[n_val:]

    splits = {
        "train": train_ids,
        "val": val_ids,
    }

    with open(SPLIT_FILE, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"Created splits: {len(train_ids)} train, {len(val_ids)} val")
    return splits


def load_splits():
    """Load train/val splits from file."""
    if not os.path.exists(SPLIT_FILE):
        raise FileNotFoundError(
            f"Splits file not found: {SPLIT_FILE}. Run prepare.py first."
        )

    with open(SPLIT_FILE, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Dataset and DataLoader
# ---------------------------------------------------------------------------


class BraTSDataset(Dataset):
    """Dataset for BraTS 3D patches with configurable augmentation."""

    def __init__(
        self, subject_ids, patch_size, augment_config=None, tumor_center_prob=0.5
    ):
        """
        Args:
            subject_ids: List of subject IDs to include
            patch_size: Tuple (D, H, W) for random patch extraction
            augment_config: Dict with augmentation settings
                - flip_prob: probability of random flipping per axis (default 0.5)
                - rotate_prob: probability of 90 degree rotation (default 0.5)
                - intensity_shift: range for intensity shifting (default 0.1)
                - intensity_scale: range for intensity scaling (default 0.1)
                - elastic_deform: whether to apply elastic deformation (default False)
            tumor_center_prob: probability of centering patch on tumor (default 0.5)
        """
        self.subject_ids = subject_ids
        self.patch_size = patch_size
        self.tumor_center_prob = tumor_center_prob

        # Default augmentation config
        self.augment_config = {
            "flip_prob": 0.5,
            "rotate_prob": 0.5,
            "intensity_shift": 0.1,
            "intensity_scale": 0.1,
            "elastic_deform": False,
        }
        if augment_config is not None:
            self.augment_config.update(augment_config)

        # Preload data paths
        self.data_paths = []
        self.seg_paths = []
        for subj_id in subject_ids:
            data_path = os.path.join(PROCESSED_DIR, f"{subj_id}_data.npy")
            seg_path = os.path.join(PROCESSED_DIR, f"{subj_id}_seg.npy")
            if os.path.exists(data_path) and os.path.exists(seg_path):
                self.data_paths.append(data_path)
                self.seg_paths.append(seg_path)

        if len(self.data_paths) == 0:
            raise RuntimeError(
                f"No preprocessed data found for {len(subject_ids)} subjects"
            )

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        # Load data
        data = np.load(self.data_paths[idx])  # (4, D, H, W)
        seg = np.load(self.seg_paths[idx])  # (D, H, W)

        # Extract random patch
        data_patch, seg_patch = self._extract_patch(data, seg)

        # Apply augmentations
        data_patch, seg_patch = self._augment(data_patch, seg_patch)

        # Convert to tensors
        data_tensor = torch.from_numpy(data_patch.copy()).float()
        seg_tensor = torch.from_numpy(seg_patch.copy()).long()

        return data_tensor, seg_tensor

    def _extract_patch(self, data, seg):
        """Extract a random patch, optionally centered on tumor."""
        d, h, w = data.shape[1:]
        pd, ph, pw = self.patch_size

        # Decide whether to center on tumor
        if random.random() < self.tumor_center_prob:
            # Find tumor voxels
            tumor_coords = np.where(seg > 0)
            if len(tumor_coords[0]) > 0:
                # Random tumor voxel
                idx = random.randint(0, len(tumor_coords[0]) - 1)
                cd = tumor_coords[0][idx]
                ch = tumor_coords[1][idx]
                cw = tumor_coords[2][idx]

                # Center patch on this voxel
                d_start = max(0, min(cd - pd // 2, d - pd))
                h_start = max(0, min(ch - ph // 2, h - ph))
                w_start = max(0, min(cw - pw // 2, w - pw))
            else:
                # No tumor, random location
                d_start = random.randint(0, max(0, d - pd))
                h_start = random.randint(0, max(0, h - ph))
                w_start = random.randint(0, max(0, w - pw))
        else:
            # Random location
            d_start = random.randint(0, max(0, d - pd))
            h_start = random.randint(0, max(0, h - ph))
            w_start = random.randint(0, max(0, w - pw))

        # Handle case where volume is smaller than patch
        if d < pd or h < ph or w < pw:
            # Pad with zeros
            data_padded = np.zeros((4, pd, ph, pw), dtype=data.dtype)
            seg_padded = np.zeros((pd, ph, pw), dtype=seg.dtype)

            # Copy available data
            copy_d = min(d, pd)
            copy_h = min(h, ph)
            copy_w = min(w, pw)
            data_padded[:, :copy_d, :copy_h, :copy_w] = data[
                :, :copy_d, :copy_h, :copy_w
            ]
            seg_padded[:copy_d, :copy_h, :copy_w] = seg[:copy_d, :copy_h, :copy_w]

            return data_padded, seg_padded

        data_patch = data[
            :, d_start : d_start + pd, h_start : h_start + ph, w_start : w_start + pw
        ]
        seg_patch = seg[
            d_start : d_start + pd, h_start : h_start + ph, w_start : w_start + pw
        ]

        return data_patch, seg_patch

    def _augment(self, data, seg):
        """Apply data augmentation."""
        cfg = self.augment_config

        # Random flipping along each axis
        if cfg["flip_prob"] > 0:
            for axis in [1, 2, 3]:  # D, H, W (skip channel axis)
                if random.random() < cfg["flip_prob"]:
                    data = np.flip(data, axis=axis)
                    seg = np.flip(seg, axis=axis - 1)  # seg doesn't have channel dim

        # Random 90-degree rotation in axial plane (H-W plane)
        if cfg["rotate_prob"] > 0 and random.random() < cfg["rotate_prob"]:
            k = random.randint(1, 3)  # 90, 180, or 270 degrees
            data = np.rot90(data, k=k, axes=(2, 3))
            seg = np.rot90(seg, k=k, axes=(1, 2))

        # Intensity augmentation (per-modality)
        if cfg["intensity_shift"] > 0 or cfg["intensity_scale"] > 0:
            for c in range(4):
                if cfg["intensity_shift"] > 0:
                    shift = random.uniform(
                        -cfg["intensity_shift"], cfg["intensity_shift"]
                    )
                    data[c] = data[c] + shift

                if cfg["intensity_scale"] > 0:
                    scale = random.uniform(
                        1 - cfg["intensity_scale"], 1 + cfg["intensity_scale"]
                    )
                    data[c] = data[c] * scale

        # Elastic deformation (expensive, disabled by default)
        if cfg.get("elastic_deform", False):
            data, seg = self._elastic_deform(data, seg)

        return data, seg

    def _elastic_deform(self, data, seg, alpha=100, sigma=10):
        """Apply elastic deformation (expensive operation)."""
        shape = data.shape[1:]

        # Random displacement fields
        dx = ndimage.gaussian_filter(np.random.randn(*shape) * alpha, sigma)
        dy = ndimage.gaussian_filter(np.random.randn(*shape) * alpha, sigma)
        dz = ndimage.gaussian_filter(np.random.randn(*shape) * alpha, sigma)

        # Create meshgrid
        x, y, z = np.meshgrid(
            np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
        )

        # Apply displacement
        indices = [
            np.clip(x + dx, 0, shape[0] - 1),
            np.clip(y + dy, 0, shape[1] - 1),
            np.clip(z + dz, 0, shape[2] - 1),
        ]

        # Interpolate
        data_deformed = np.zeros_like(data)
        for c in range(4):
            data_deformed[c] = ndimage.map_coordinates(
                data[c], indices, order=1, mode="constant"
            )

        seg_deformed = ndimage.map_coordinates(
            seg.astype(float), indices, order=0, mode="constant"
        ).astype(seg.dtype)

        return data_deformed, seg_deformed


def make_dataloader(split, batch_size, patch_size, augment_config=None, num_workers=4):
    """
    Create an infinite dataloader for train or val split.

    Args:
        split: 'train' or 'val'
        batch_size: samples per batch
        patch_size: tuple (D, H, W)
        augment_config: dict of augmentation settings (only applied to train)
        num_workers: dataloader workers

    Returns:
        Infinite iterator yielding (data, seg) batches
    """
    splits = load_splits()
    subject_ids = splits[split]

    # Only augment training data
    aug_config = (
        augment_config
        if split == "train"
        else {
            "flip_prob": 0,
            "rotate_prob": 0,
            "intensity_shift": 0,
            "intensity_scale": 0,
        }
    )

    dataset = BraTSDataset(
        subject_ids=subject_ids,
        patch_size=patch_size,
        augment_config=aug_config,
        tumor_center_prob=0.5 if split == "train" else 0.0,
    )

    # Detect if running on MPS (Apple Silicon) - multiprocessing has issues
    import torch

    use_multiprocessing = num_workers > 0
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # MPS has issues with multiprocessing, use fewer workers
        num_workers = min(num_workers, 0)  # Disable multiprocessing on MPS
        use_multiprocessing = False

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False if not use_multiprocessing else True,
        drop_last=True,
    )

    # Infinite iterator
    while True:
        for batch in loader:
            yield batch


# ---------------------------------------------------------------------------
# Evaluation (DO NOT MODIFY - this is the fixed metric)
# ---------------------------------------------------------------------------


def compute_dice(pred, target, labels):
    """
    Compute Dice coefficient for a set of labels.

    Dice = 2 * |P intersection T| / (|P| + |T|)

    Args:
        pred: predicted segmentation tensor (B, D, H, W)
        target: ground truth segmentation tensor (B, D, H, W)
        labels: list of label indices to include in this region

    Returns:
        Dice score (float, 0-1)
    """
    pred_mask = torch.zeros_like(pred, dtype=torch.bool)
    target_mask = torch.zeros_like(target, dtype=torch.bool)

    for label in labels:
        pred_mask |= pred == label
        target_mask |= target == label

    intersection = (pred_mask & target_mask).sum().float()
    union = pred_mask.sum().float() + target_mask.sum().float()

    if union == 0:
        return 1.0  # Both empty = perfect match

    dice = (2.0 * intersection / union).item()
    return dice


@torch.no_grad()
def evaluate_dice(model, batch_size, patch_size, device="cuda"):
    """
    Compute mean Dice score across all tumor regions (WT, TC, ET).

    This is the fixed evaluation metric. DO NOT MODIFY.

    Args:
        model: segmentation model (takes input (B, 4, D, H, W), returns logits (B, 4, D, H, W))
        batch_size: batch size for evaluation
        patch_size: patch size tuple (D, H, W)
        device: 'cuda' or 'mps' or 'cpu'

    Returns:
        dict with keys:
            - 'mean': average Dice across all regions (PRIMARY METRIC)
            - 'WT': Whole Tumor Dice
            - 'TC': Tumor Core Dice
            - 'ET': Enhancing Tumor Dice

    Uses random patches from validation set. Results may have small variance
    due to random sampling, but this is acceptable for the 5-minute time budget.
    """
    model.eval()

    val_loader = make_dataloader(
        "val", batch_size, patch_size, augment_config=None, num_workers=2
    )

    all_dice = {"WT": [], "TC": [], "ET": []}

    for step in range(EVAL_SAMPLES):
        data, seg_gt = next(val_loader)
        data = data.to(device)
        seg_gt = seg_gt.to(device)

        # Forward pass
        logits = model(data)

        # Handle deep supervision (take main output if tuple)
        if isinstance(logits, tuple):
            logits = logits[0]

        pred = logits.argmax(dim=1)

        # Compute Dice for each region
        for region_name, region_labels in TUMOR_REGIONS.items():
            dice = compute_dice(pred, seg_gt, region_labels)
            all_dice[region_name].append(dice)

    # Average across samples
    results = {k: sum(v) / len(v) for k, v in all_dice.items()}
    results["mean"] = sum(results[k] for k in ["WT", "TC", "ET"]) / 3

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Prepare BraTS 2021 data for autoresearch"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: only download and process 20 subjects for testing",
    )
    parser.add_argument(
        "--num-subjects",
        type=int,
        default=-1,
        help="Number of subjects to process (-1 = all)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of parallel workers for preprocessing",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download, only preprocess existing data",
    )
    args = parser.parse_args()

    print(f"Project directory: {PROJECT_ROOT}")
    print()

    # Step 1: Download data
    if not args.skip_download:
        print("Step 1: Downloading BraTS 2021 data from Kaggle...")
        success = download_data()
        if not success:
            print("Download failed. Please set up Kaggle credentials and try again.")
            sys.exit(1)
        print()

    # Step 2: Get subject list
    print("Step 2: Finding subjects...")
    subject_dirs = get_subject_dirs()
    print(f"Found {len(subject_dirs)} subjects")

    # Limit subjects if requested
    if args.quick:
        subject_dirs = subject_dirs[:20]
        print(f"Quick mode: using only {len(subject_dirs)} subjects")
    elif args.num_subjects > 0:
        subject_dirs = subject_dirs[: args.num_subjects]
        print(f"Using {len(subject_dirs)} subjects")
    print()

    # Step 3: Preprocess
    print("Step 3: Preprocessing subjects...")
    processed_ids = preprocess_all(subject_dirs, num_workers=args.num_workers)
    print()

    # Step 4: Create splits
    print("Step 4: Creating train/val splits...")
    create_splits(processed_ids)
    print()

    # Step 5: Verify
    print("Step 5: Verifying setup...")
    splits = load_splits()
    print(f"  Train subjects: {len(splits['train'])}")
    print(f"  Val subjects: {len(splits['val'])}")

    # Test loading
    print("  Testing data loading...")
    try:
        dataset = BraTSDataset(
            splits["train"][:1], patch_size=DEFAULT_PATCH_SIZE, augment_config=None
        )
        data, seg = dataset[0]
        print(f"  Data shape: {data.shape}")
        print(f"  Seg shape: {seg.shape}")
        print(f"  Seg unique values: {torch.unique(seg).tolist()}")
    except Exception as e:
        print(f"  ERROR: {e}")
        sys.exit(1)

    print()
    print("Done! Ready to train.")
    print()
    print("Next steps:")
    print("  1. Run: uv run train.py")
    print("  2. Or start autonomous research with program.md")


if __name__ == "__main__":
    main()
