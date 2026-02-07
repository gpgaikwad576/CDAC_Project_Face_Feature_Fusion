# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a GAN-based face swapping project implementing identity-preserving face synthesis using ArcFace embeddings and Adaptive Instance Normalization (AdaIN). The project contains three implementations with different tradeoffs.

## Repository Structure

- **ReSwapper MultiSOurce/** - Primary implementation with multi-source embedding fusion for robust identity transfer
- **ReSwapper Single Source/** - Simplified single-source face swapping with landmark-based alignment and Poisson blending
- **SimSwap/** - Alternative implementation for HPC training (includes SLURM scripts)
- **ui.py** - Streamlit web interface for comparing models

## Common Commands

### Installation
```bash
pip install -r "ReSwapper MultiSOurce/requirements.txt"
```

### Training (Multi-Source)
```bash
cd "ReSwapper MultiSOurce"
python train.py \
    --dataset datasets/VGGFace2-HQ \
    --name experiment_name \
    --num_sources 5 \
    --batchSize 4 \
    --total_steps 100000 \
    --lambda_L1 2.0 \
    --lambda_id 30.0
```

Key training arguments:
- `--lambda_L1` (default 2.0): Reconstruction loss weight (lower to reduce target identity leakage)
- `--lambda_feat` (default 0.0): Feature matching loss (disabled by default as it pushes toward target)
- `--lambda_id` (default 30.0): Identity preservation loss (higher enforces source identity)
- `--load_pretrain`: Resume from checkpoint directory

### Inference (Multi-Source)
```bash
cd "ReSwapper MultiSOurce"
python inference/inference_demo.py \
    --generator checkpoints/experiment_name/checkpoint_final.pth \
    --source_images source1.jpg source2.jpg source3.jpg \
    --target_image target.jpg \
    --output result.jpg
```

Batch mode:
```bash
python inference/inference_demo.py \
    --generator checkpoints/model.pth \
    --batch_mode \
    --source_dir /path/to/sources \
    --target_dir /path/to/targets \
    --output_dir /path/to/results
```

### Inference (Single Source)
```bash
cd "ReSwapper Single Source"
python inf_gan.py \
    --source source.jpg \
    --target target.webp \
    --output output.jpg \
    --model_path path/to/model.pth \
    --arcface_path arcface_w600k_r50.pth
```

### Web UI
```bash
streamlit run ui.py
```

## Architecture

### Generator (Generator_Adain_Upsample)
The generator uses a U-Net-like architecture with AdaIN-based style injection:
1. **Encoder**: Extracts spatial features from target face
2. **StyleBlocks** (6 blocks): Inject source identity via AdaIN with learnable gates
3. **Decoder**: Synthesizes face with source identity + target structure

Key files:
- `models/fs_networks_fix.py` - Generator architecture
- `model_comps.py` - F_mapping, AdaIN, and building blocks

### Discriminator (ProjectedDiscriminator)
Uses pretrained EfficientNet backbone with multi-scale feature processing:
- `pg_modules/projected_discriminator.py` - Main discriminator
- `pg_modules/projector.py` - EfficientNet feature projector

### Identity Extraction
- **ArcFace** (`iresnet.py`): Extracts 512D identity embeddings from aligned 112x112 faces
- **emap.npy**: Transformation matrix projecting embeddings to generator's latent space
- **EmbeddingFusion** (`embedding_fusion.py`): Combines multiple source embeddings via normalized mean pooling

### Face Detection & Alignment
- Multi-Source: MediaPipe (`detect_crop.py`) with blaze_face_short_range.tflite
- Single-Source: InsightFace buffalo_l model with 5-point landmark alignment (`face_align.py`)

## Required Pretrained Models

- `arcface_w600k_r50.pth` - ArcFace ResNet-50 weights
- `emap.npy` - Embedding transformation matrix (in ReSwapper MultiSOurce/)
- `blaze_face_short_range.tflite` - MediaPipe face detector (Multi-Source)
- `models/buffalo_l/` - InsightFace models (Single-Source)

## Dataset Structure

VGGFace2-HQ format:
```
datasets/VGGFace2-HQ/
    identity_name_1/
        image1.jpg
        image2.jpg
        ...
    identity_name_2/
        ...
```
Minimum 3 images per identity for multi-source training.

## Checkpoint Format

Saved to `checkpoints/{name}/checkpoint_{step}.pth`:
- `netG_state_dict` - Generator weights
- `netD_state_dict` - Discriminator weights
- `optimizer_G_state_dict` / `optimizer_D_state_dict` - Optimizer states
- `args` - Training arguments
- `step` - Current training step

## Key Implementation Details

- Image normalization: `(img - 0.5) / 0.5` → [-1, 1] range
- Generator output uses Tanh activation
- StyleBlock gates initialized to ~0.1 (favors source identity)
- Single-Source uses Poisson blending (`Image.blend_swapped_image`) for seamless integration
- Automatic CPU fallback when CUDA unavailable
