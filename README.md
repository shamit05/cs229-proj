# Affordance Policy - Code Repository

## Project Structure

```
affordance-policy/
├── data/
│   ├── collection/          # Data collection scripts using iPhumi
│   ├── preprocessing/       # Affordance label generation pipeline
│   └── datasets/           # Processed training/validation/test data
├── models/
│   ├── affordance/         # Affordance model implementations
│   │   ├── unet.py        # Simple U-Net baseline
│   │   └── dinov3_dpt.py  # DINOv3-DPT model
│   ├── diffusion/          # Diffusion policy implementation
│   └── utils/              # Model utilities and helpers
├── training/
│   ├── train_affordance.py # Affordance model training
│   └── train_policy.py     # Diffusion policy training
├── deployment/
│   ├── robot_interface.py  # Robot control interface
│   └── inference.py        # Real-time inference pipeline
├── evaluation/
│   ├── metrics.py          # Evaluation metrics
│   └── visualize.py        # Result visualization tools
└── configs/
    ├── affordance_config.yaml
    └── policy_config.yaml
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU training)
- iPhone 15 Pro (for data collection)
- Robot gripper with ArUco tags

### Dependencies

```bash
# Clone repository
git clone https://github.com/[username]/affordance-policy.git
cd affordance-policy

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Required Packages

```txt
# Core dependencies
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
opencv-python>=4.8.0
matplotlib>=3.7.0

# Vision models
transformers>=4.30.0  # For DINOv3
timm>=0.9.0

# Diffusion
diffusers>=0.21.0
accelerate>=0.20.0

# Point tracking
tapnet  # For affordance preprocessing

# Robot control
pyrealsense2  # Camera interface
scipy>=1.10.0
pyyaml>=6.0

# Data collection (iOS specific)
# Requires separate iPhumi app installation
```

## Data Collection

### 1. Setup iPhumi System

```bash
# Install iPhumi dependencies
cd data/collection
pip install -r iphumi_requirements.txt

# Configure iPhone connection
python setup_iphumi.py --device_id YOUR_IPHONE_ID
```

### 2. Collect Demonstrations

```bash
# Start data collection server
python collect_demonstrations.py \
    --task pick_place \
    --output_dir data/raw_demonstrations \
    --num_demos 80
```

### 3. Generate Affordance Labels

```bash
# Run preprocessing pipeline
python data/preprocessing/generate_labels.py \
    --input_dir data/raw_demonstrations \
    --output_dir data/processed \
    --track_method tapnet \
    --primitives pick,place
```

## Training

### Train Affordance Model

```bash
# Train DINOv3-DPT model
python training/train_affordance.py \
    --model dinov3_dpt \
    --data_path data/processed \
    --batch_size 16 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir checkpoints/affordance

# Train baseline U-Net
python training/train_affordance.py \
    --model unet \
    --data_path data/processed \
    --batch_size 32 \
    --epochs 100 \
    --lr 1e-3 \
    --output_dir checkpoints/unet_baseline
```

### Train Diffusion Policy

```bash
# Train affordance-conditioned policy
python training/train_policy.py \
    --affordance_checkpoint checkpoints/affordance/best_model.pth \
    --data_path data/processed \
    --batch_size 8 \
    --epochs 200 \
    --diffusion_steps 100 \
    --prediction_horizon 16 \
    --output_dir checkpoints/policy
```

## Evaluation

### Run Evaluation Suite

```bash
# Evaluate on test sets
python evaluation/evaluate.py \
    --policy_checkpoint checkpoints/policy/best_model.pth \
    --affordance_checkpoint checkpoints/affordance/best_model.pth \
    --test_data data/test \
    --environments seen,unseen_lighting,unseen_background \
    --output_dir results/
```

### Generate Visualizations

```bash
# Create affordance heatmap visualizations
python evaluation/visualize.py \
    --checkpoint checkpoints/affordance/best_model.pth \
    --input_images data/test/sample_images \
    --output_dir results/visualizations
```

## Real Robot Deployment

### 1. Setup Robot Interface

```bash
# Configure robot connection
python deployment/setup_robot.py \
    --robot_ip 192.168.1.100 \
    --gripper_port /dev/ttyUSB0
```

### 2. Run Live Inference

```bash
# Deploy affordance policy on robot
python deployment/run_policy.py \
    --policy_checkpoint checkpoints/policy/best_model.pth \
    --affordance_checkpoint checkpoints/affordance/best_model.pth \
    --camera_id 0 \
    --control_freq 10  # Hz
```

## Configuration Files

### affordance_config.yaml
```yaml
model:
  type: dinov3_dpt
  encoder:
    model_name: dinov3_base_patch14
    freeze: true
  decoder:
    num_layers: 6
    hidden_dim: 768
    num_heads: 12
    use_cross_attention: true
    
training:
  batch_size: 16
  learning_rate: 1e-4
  num_epochs: 100
  warmup_epochs: 10
  
data:
  image_size: [224, 224]
  augmentation:
    random_crop: true
    color_jitter: 0.2
```

### policy_config.yaml
```yaml
diffusion:
  num_steps: 100
  beta_schedule: linear
  beta_start: 0.0001
  beta_end: 0.02
  
policy:
  observation_horizon: 2
  action_horizon: 8
  prediction_horizon: 16
  
training:
  batch_size: 8
  learning_rate: 5e-5
  num_epochs: 200
```

## Key Implementation Details

### Affordance Preprocessing
- **Grasp Detection**: Sliding window on ArUco tag distances (10 frame window)
- **Point Tracking**: TAPNet for backward tracking from grasp events
- **Label Generation**: Automatic keypoint placement for pick/place primitives

### Model Architecture
- **DINOv3 Encoder**: Frozen backbone for feature extraction
- **DPT Decoder**: 6-layer transformer with cross-attention
- **Diffusion Policy**: DDPM with conditional denoising in action space

### Training Strategy
- **Two-stage Training**: Affordance model first, then policy
- **Data Split**: 95% train, 5% validation
- **Augmentation**: Random crops, color jittering for robustness
