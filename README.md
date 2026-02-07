# Face Feature Fusion

A deep learning project for high-quality face swapping using multi-source identity embedding fusion and GAN-based synthesis.

## Overview

This project implements identity-preserving face swapping by combining multiple source face images into a unified identity embedding, then transferring that identity onto a target face while preserving the target's pose, expression, and lighting. The approach uses ArcFace for identity extraction and Adaptive Instance Normalization (AdaIN) for style injection.

### Key Features

- **Multi-Source Fusion**: Combine multiple source images for more robust identity representation
- **Identity Preservation**: High-fidelity identity transfer using ArcFace embeddings
- **Pose Invariance**: Maintains target face pose, expression, and scene context
- **Seamless Blending**: Poisson blending for natural integration (Single-Source mode)
- **Web Interface**: Streamlit-based UI for easy model comparison

## Architecture

```
┌─────────────────┐     ┌─────────────────┐
│  Source Images  │     │  Target Image   │
│   (N images)    │     │                 │
└────────┬────────┘     └────────┬────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│    ArcFace      │     │  Face Detector  │
│   (Identity)    │     │   & Alignment   │
└────────┬────────┘     └────────┬────────┘
         │                       │
         ▼                       │
┌─────────────────┐              │
│ Embedding Fusion│              │
│ (Mean Pooling)  │              │
└────────┬────────┘              │
         │                       │
         ▼                       ▼
┌─────────────────────────────────────────┐
│              Generator                   │
│  ┌─────────┐  ┌──────────┐  ┌────────┐  │
│  │ Encoder │→ │StyleBlocks│→ │Decoder │  │
│  │(Target) │  │  (AdaIN)  │  │        │  │
│  └─────────┘  └──────────┘  └────────┘  │
└─────────────────────┬───────────────────┘
                      │
                      ▼
              ┌───────────────┐
              │ Swapped Face  │
              └───────────────┘
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/CDAC_Project_Face_Feature_Fusion.git
cd CDAC_Project_Face_Feature_Fusion

# Install dependencies
pip install -r "ReSwapper MultiSOurce/requirements.txt"
```

### Required Model Files

Download and place the following pretrained models:

| Model | Description | Location |
|-------|-------------|----------|
| `arcface_w600k_r50.pth` | ArcFace ResNet-50 identity encoder | Project root or model directory |
| `emap.npy` | Embedding transformation matrix | `ReSwapper MultiSOurce/` |
| `blaze_face_short_range.tflite` | MediaPipe face detector | For Multi-Source inference |
| `buffalo_l/` | InsightFace detection models | `models/buffalo_l/` for Single-Source |

## Usage

### Multi-Source Face Swapping

Use multiple source images for robust identity transfer:

```bash
cd "ReSwapper MultiSOurce"

python inference/inference_demo.py \
    --generator checkpoints/model.pth \
    --source_images person1.jpg person2.jpg person3.jpg \
    --target_image target.jpg \
    --output result.jpg
```

**Batch Processing:**

```bash
python inference/inference_demo.py \
    --generator checkpoints/model.pth \
    --batch_mode \
    --source_dir ./sources \
    --target_dir ./targets \
    --output_dir ./results \
    --num_sources 5
```

### Single-Source Face Swapping

Faster inference with seamless blending:

```bash
cd "ReSwapper Single Source"

python inf_gan.py \
    --source source.jpg \
    --target target.jpg \
    --output output.jpg \
    --model_path path/to/generator.pth \
    --arcface_path arcface_w600k_r50.pth
```

### Web Interface

Launch the comparison dashboard:

```bash
streamlit run ui.py
```

## Training

### Dataset Preparation

Organize your dataset in VGGFace2-HQ format:

```
datasets/VGGFace2-HQ/
├── person_001/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
├── person_002/
│   └── ...
└── ...
```

Each identity should have at least 3-5 images for effective multi-source training.

### Training Command

```bash
cd "ReSwapper MultiSOurce"

python train.py \
    --dataset datasets/VGGFace2-HQ \
    --name my_experiment \
    --num_sources 5 \
    --batchSize 4 \
    --total_steps 100000 \
    --lambda_L1 2.0 \
    --lambda_id 30.0
```

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | Required | Path to training dataset |
| `--name` | `multi_source_reswapper` | Experiment name |
| `--num_sources` | 5 | Number of source images per identity |
| `--batchSize` | 4 | Training batch size |
| `--total_steps` | 100000 | Total training iterations |
| `--lambda_L1` | 2.0 | Reconstruction loss weight |
| `--lambda_id` | 30.0 | Identity preservation loss weight |
| `--lr_g` | 0.00005 | Generator learning rate |
| `--lr_d` | 0.0001 | Discriminator learning rate |
| `--load_pretrain` | - | Resume from checkpoint |

### Monitoring Training

Training logs are saved to TensorBoard:

```bash
tensorboard --logdir runs/
```

Checkpoints are saved to `checkpoints/{name}/` and sample outputs to `samples/{name}/`.

## Project Structure

```
CDAC_Project_Face_Feature_Fusion/
├── ReSwapper MultiSOurce/       # Multi-source implementation
│   ├── train.py                 # Training script
│   ├── model_comps.py           # Neural network components
│   ├── embedding_fusion.py      # Embedding fusion logic
│   ├── iresnet.py               # ArcFace backbone
│   ├── multi_source_dataset.py  # Dataset loader
│   ├── models/
│   │   ├── fs_networks_fix.py   # Generator architecture
│   │   └── projected_model.py   # Model wrapper
│   ├── pg_modules/
│   │   ├── projected_discriminator.py
│   │   └── projector.py         # EfficientNet projector
│   └── inference/
│       └── inference_demo.py    # Inference script
│
├── ReSwapper Single Source/     # Single-source implementation
│   ├── inf_gan.py               # Inference script
│   ├── face_align.py            # Landmark-based alignment
│   └── Image.py                 # Blending utilities
│
├── SimSwap/                     # HPC training variant
│   ├── train.py
│   └── train.sh                 # SLURM submission script
│
├── ui.py                        # Streamlit web interface
└── README.md
```

## Technical Details

### Generator Architecture

The generator uses a U-Net structure with AdaIN-based style injection:

- **Encoder**: Extracts spatial features from target face (conv layers with stride 2)
- **StyleBlocks**: 6 residual blocks with AdaIN for identity injection
- **Decoder**: Bilinear upsampling with conv layers, Tanh output activation

### Loss Functions

| Loss | Weight | Purpose |
|------|--------|---------|
| Adversarial (GAN) | 1.0 | Realism |
| L1 Reconstruction | 2.0 | Structural similarity |
| Identity (Cosine) | 30.0 | Source identity preservation |

### Discriminator

ProjectedDiscriminator with pretrained EfficientNet-Lite0 backbone for robust feature extraction and multi-scale processing.

## Requirements

Core dependencies:

- PyTorch 2.x
- torchvision
- OpenCV
- MediaPipe (Multi-Source)
- InsightFace (Single-Source)
- timm (EfficientNet)
- Streamlit (Web UI)

See `requirements.txt` for complete list.

## Acknowledgments

This project builds upon research and implementations from:

- [ArcFace](https://github.com/deepinsight/insightface) - Identity embedding extraction
- [SimSwap](https://github.com/neuralchen/SimSwap) - Face swapping architecture
- [ReSwapper](https://github.com/AyushKumar123456789/ReSwapper) - Multi-source approach
- [Projected GANs](https://github.com/autonomousvision/projected-gan) - Discriminator architecture

## License

This project is for research and educational purposes.

---

*Developed as part of CDAC Project on Face Feature Fusion*
