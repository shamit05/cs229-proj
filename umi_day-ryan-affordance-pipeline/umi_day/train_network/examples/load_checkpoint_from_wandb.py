#!/usr/bin/env python3
"""
Example script to load a checkpoint and config from wandb artifacts.
This demonstrates how to restore a trained model with its configuration.
"""

import torch
import wandb
import yaml
from omegaconf import OmegaConf
from pathlib import Path


def load_checkpoint_from_wandb(artifact_name: str, project: str = "multi_primitive_affordance", entity: str = "umi-lab"):
    """
    Load a checkpoint and config from wandb artifacts.

    Args:
        artifact_name: Name of the wandb artifact (e.g., "multi-primitive-affordance-model-best")
        project: Wandb project name
        entity: Wandb entity name

    Returns:
        tuple: (checkpoint_dict, config_dict, model_state_dict)
    """
    # Initialize wandb API
    api = wandb.Api()

    # Get the artifact
    artifact = api.artifact(f"{entity}/{project}/{artifact_name}:latest")

    # Download the artifact to a temporary directory
    artifact_dir = artifact.download()

    # Load the checkpoint
    checkpoint_path = Path(artifact_dir) / "model_best.pth"  # or "model_final.pth", "checkpoint_latest.pth"
    if not checkpoint_path.exists():
        # Try other possible checkpoint names
        for name in ["checkpoint_latest.pth", "model_final.pth", "checkpoint_epoch_50.pth"]:
            checkpoint_path = Path(artifact_dir) / name
            if checkpoint_path.exists():
                break

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Load the config
    config_path = Path(artifact_dir) / "config.yaml"
    with open(config_path, 'r') as f:
        config_yaml = f.read()

    config_dict = yaml.safe_load(config_yaml)

    # Extract model state dict
    model_state_dict = checkpoint.get('model_state_dict', checkpoint)

    print(f"✅ Successfully loaded checkpoint from {artifact_name}")
    print(f"   - Model parameters: {checkpoint.get('model_info', {}).get('total_parameters', 'unknown')}")
    print(f"   - Training epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"   - Best validation loss: {checkpoint.get('best_val_loss', 'unknown')}")
    print(f"   - Input type: {config_dict.get('input_type', 'unknown')}")
    print(f"   - Number of primitives: {config_dict.get('num_primitives', 'unknown')}")

    return checkpoint, config_dict, model_state_dict


def recreate_model_from_checkpoint(checkpoint: dict, config: dict, device: str = 'cuda'):
    """
    Recreate the model from checkpoint and config.

    Args:
        checkpoint: Loaded checkpoint dictionary
        config: Loaded config dictionary
        device: Device to put the model on

    Returns:
        model: Recreated model with loaded weights
    """
    from umi_day.train_network.model.vision.multi_primitive_unet import MultiPrimitiveUnet, MultiPrimitiveUnetLight

    # Determine input channels based on config
    input_type = config.get('input_type', 'rgb')
    if input_type == 'rgb':
        in_channels = 6  # current + goal RGB
    elif input_type == 'depth':
        in_channels = 2  # current + goal depth
    elif input_type == 'rgb_depth':
        in_channels = 8  # current + goal RGB+depth
    else:
        raise ValueError(f"Unknown input_type: {input_type}")

    num_primitives = config.get('num_primitives', 3)

    # Create model based on config
    if config.get('model', {}).get('use_lightweight_model', False):
        model = MultiPrimitiveUnetLight(
            in_channels=in_channels,
            out_channels=num_primitives,
            base_channels=config.get('model', {}).get('base_channels', 32),
            depth=config.get('model', {}).get('depth', 3)
        )
    else:
        model = MultiPrimitiveUnet(
            in_channels=in_channels,
            out_channels=num_primitives,
            base_channels=config.get('model', {}).get('base_channels', 64),
            depth=config.get('model', {}).get('depth', 4),
            dropout_rate=config.get('model', {}).get('dropout_rate', 0.1),
            use_attention=config.get('model', {}).get('use_attention', True)
        )

    # Load the state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"✅ Model recreated with {sum(p.numel() for p in model.parameters()):,} parameters")

    return model


def main():
    """Example usage of loading checkpoint from wandb."""

    # Example 1: Load best model
    print("Loading best model from wandb...")
    checkpoint, config, state_dict = load_checkpoint_from_wandb("multi-primitive-affordance-model-best")

    # Recreate the model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = recreate_model_from_checkpoint(checkpoint, config, device)

    # Example 2: Load latest checkpoint
    print("\nLoading latest checkpoint from wandb...")
    checkpoint, config, state_dict = load_checkpoint_from_wandb("multi-primitive-affordance-checkpoint-latest")

    # Example 3: Load specific epoch checkpoint
    print("\nLoading epoch 50 checkpoint from wandb...")
    checkpoint, config, state_dict = load_checkpoint_from_wandb("multi-primitive-affordance-checkpoint-epoch-50")

    print("\n✅ All checkpoints loaded successfully!")
    print("You can now use the loaded model for inference or continue training.")


if __name__ == "__main__":
    main()