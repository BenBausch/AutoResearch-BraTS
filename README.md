# autoresearch-brats

Autonomous AI research for brain tumor segmentation on the BraTS 2021 challenge.

Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) for LLM training, this project adapts the concept for medical image segmentation. Give an AI agent a 3D U-Net training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the Dice score improved, keeps or discards, and repeats.

## How it works

The repo has three core files:

- **`prepare.py`** - Fixed constants, data download/preprocessing, dataloader, and evaluation. Not modified by the agent.
- **`train.py`** - The single file the agent edits. Contains the 3D U-Net model, optimizer, loss functions, and training loop. Everything is fair game.
- **`program.md`** - Instructions for the AI agent. Point your agent here and let it go.

Training runs for a **fixed 5-minute time budget**. The metric is **val_dice** (mean Dice score across Whole Tumor, Tumor Core, and Enhancing Tumor) - higher is better.

## Quick start

### Requirements

- Python 3.10+
- Single NVIDIA GPU (tested on A100) or Apple Silicon (MPS) for testing
- [uv](https://docs.astral.sh/uv/) package manager
- [Kaggle API credentials](https://www.kaggle.com/docs/api) for data download

### Setup

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync

# 3. Set up Kaggle credentials (required for data download)
# Go to https://www.kaggle.com/settings -> "Generate New Token" under API section
# Then either:
export KAGGLE_API_TOKEN=<your_token>  # Option 1: Environment variable (recommended)
# Or save to ~/.kaggle/access_token    # Option 2: Token file

# 4. Download and preprocess data (~13GB, takes a while)
uv run prepare.py

# Or for quick testing with only 20 subjects:
uv run prepare.py --quick

# 5. Run a single training experiment (~5 min)
uv run train.py
```

### Running the agent

Spin up your Claude/Codex/GPT agent in this repo, then prompt:

```
Hi, have a look at program.md and let's kick off a new experiment! Let's do the setup first.
```

The agent will create an experiment branch, establish a baseline, and start iterating autonomously.

## Project structure

```
prepare.py      - constants, data prep, dataloader, evaluation (do not modify)
train.py        - model, optimizer, training loop (agent modifies this)
program.md      - agent instructions
pyproject.toml  - dependencies
README.md       - this file
data/           - downloaded BraTS data (created by prepare.py, git-ignored)
processed/      - preprocessed numpy arrays (created by prepare.py, git-ignored)
splits.json     - train/val split (created by prepare.py, git-ignored)
```

## BraTS 2021 Dataset

The [BraTS 2021 challenge](https://www.synapse.org/#!Synapse:syn25829067/wiki/610863) uses multi-modal MRI scans for brain tumor segmentation:

**Input modalities (4 channels):**
- T1: T1-weighted MRI
- T1ce: T1-weighted with gadolinium contrast
- T2: T2-weighted MRI
- FLAIR: T2 Fluid Attenuated Inversion Recovery

**Segmentation classes:**
- Background (0)
- NCR: Necrotic tumor core (1)
- ED: Peritumoral edematous/invaded tissue (2)
- ET: GD-enhancing tumor (3, originally labeled 4)

**Evaluation regions:**
- WT (Whole Tumor): All tumor labels (1, 2, 3)
- TC (Tumor Core): NCR + ET (1, 3)
- ET (Enhancing Tumor): ET only (3)

The primary metric is the mean Dice score across all three regions.

## Baseline model

The default model is a 3D U-Net with:
- 4 encoder/decoder levels
- 32 base channels with [1, 2, 4, 8] multipliers
- Instance normalization + LeakyReLU
- Deep supervision at intermediate decoder levels
- DiceCE loss (combined Dice + Cross-Entropy)
- AdamW optimizer with warmup/cooldown LR schedule

Expected baseline performance: ~0.75-0.82 mean Dice (varies with training data subset).

## Platform support

**NVIDIA GPUs (CUDA):**
- Full support with mixed precision (bfloat16)
- A100 80GB: Full 128x128x128 patches, batch size 2-4
- RTX 4090/3090: Reduce patch size to 96x96x96 or batch size to 1

**Apple Silicon (MPS):**
- Supported for testing/development
- Use `--quick` mode with smaller patch sizes
- Slower than CUDA, no torch.compile support

**CPU:**
- Works but very slow, not recommended for actual experiments

## Citations

If you use this code or the BraTS dataset, please cite:

```bibtex
@article{baid2021rsna,
  title={The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification},
  author={Baid, Ujjwal and others},
  journal={arXiv preprint arXiv:2107.02314},
  year={2021}
}

@article{menze2014multimodal,
  title={The multimodal brain tumor image segmentation benchmark (BRATS)},
  author={Menze, Bjoern H and others},
  journal={IEEE transactions on medical imaging},
  volume={34},
  number={10},
  pages={1993--2024},
  year={2014}
}

@article{bakas2017advancing,
  title={Advancing the cancer genome atlas glioma MRI collections with expert segmentation labels and radiomic features},
  author={Bakas, Spyridon and others},
  journal={Scientific data},
  volume={4},
  number={1},
  pages={1--12},
  year={2017}
}
```

## License

MIT

## Acknowledgments

- [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) for the original concept
- [BraTS Challenge](https://www.med.upenn.edu/cbica/brats/) organizers for the dataset
- [MONAI](https://monai.io/) community for medical imaging best practices
