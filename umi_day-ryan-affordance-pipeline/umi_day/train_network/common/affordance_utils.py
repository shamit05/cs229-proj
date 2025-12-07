"""
Shared utilities for affordance training and extraction pipelines.
Contains common functions for model loading, input processing, and configuration handling.
"""

import torch
import shutil
import os
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, Union
import io
import yaml


def get_input_channels(input_type: str) -> int:
    """
    Get the number of input channels based on input type.

    Args:
        input_type: Type of input ('rgb', 'depth', 'rgb_depth')

    Returns:
        Number of input channels (accounting for current+goal concatenation)

    Raises:
        ValueError: If input_type is not recognized
    """
    if input_type == 'rgb':
        return 6  # 3 (current RGB) + 3 (goal RGB)
    elif input_type == 'depth':
        return 2  # 1 (current depth) + 1 (goal depth)
    elif input_type == 'rgb_depth':
        return 8  # 4 (current RGB+depth) + 4 (goal RGB+depth)
    else:
        raise ValueError(f"Unknown input_type: {input_type}. Must be 'rgb', 'depth', or 'rgb_depth'")


def normalize_inputs(inputs: torch.Tensor, input_type: str) -> torch.Tensor:
    """
    Normalize inputs based on input type.

    Args:
        inputs: Input tensor to normalize
        input_type: Type of input ('rgb', 'depth', 'rgb_depth')

    Returns:
        Normalized input tensor

    Raises:
        ValueError: If input_type is not recognized
    """
    if input_type == 'rgb':
        return inputs / 255.0
    elif input_type == 'depth':
        return inputs / 0.75
    elif input_type == 'rgb_depth':
        rgb_channels = inputs[:, :6] / 255.0  # current+goal RGB
        depth_channels = inputs[:, 6:8] / 0.75  # current+goal depth
        return torch.cat([rgb_channels, depth_channels], dim=1)
    else:
        raise ValueError(f"Unknown input_type: {input_type}. Must be 'rgb', 'depth', or 'rgb_depth'")


def load_checkpoint(checkpoint_path: str, device: str = "cuda") -> Dict[str, Any]:
    """
    Load a checkpoint with robust error handling.

    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to load the checkpoint to

    Returns:
        Loaded checkpoint dictionary

    Raises:
        FileNotFoundError: If checkpoint file doesn't exist
        RuntimeError: If checkpoint loading fails
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        return checkpoint
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint {checkpoint_path}: {e}")


def extract_model_state_dict(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract model state dict from checkpoint with multiple possible key names.

    Args:
        checkpoint: Loaded checkpoint dictionary

    Returns:
        Model state dictionary

    Raises:
        ValueError: If no valid model state dict is found
    """
    # Try multiple possible key names for model state dict
    possible_keys = ['model_state_dict', 'model', 'state_dict']

    for key in possible_keys:
        if key in checkpoint:
            return checkpoint[key]

    # If checkpoint is directly the state dict
    if isinstance(checkpoint, dict) and any(key.endswith('weight') or key.endswith('bias') for key in checkpoint.keys()):
        return checkpoint

    raise ValueError("Could not find model state dict in checkpoint. Tried keys: {}".format(possible_keys))


def process_dataset_name(dataset_path: str) -> str:
    """
    Process dataset path to extract a simplified name.

    Args:
        dataset_path: Path to dataset file

    Returns:
        Simplified dataset name
    """
    stem = Path(dataset_path).stem
    if stem.startswith("replay_buffer_affordance_"):
        return stem.replace("replay_buffer_affordance_", "")
    elif stem.startswith("replay_buffer_"):
        return stem.replace("replay_buffer_", "")
    else:
        return stem


def create_output_name(dataset_paths: list[str], model_type: str = None, max_names: int = 3) -> str:
    """
    Create output name from multiple dataset paths with model type and date.

    Args:
        dataset_paths: List of dataset paths
        model_type: Model type used for extraction (e.g., 'simple', 'dinov3_dpt')
        max_names: Maximum number of dataset names to include

    Returns:
        Combined output name with model type and timestamp
    """
    import datetime

    dataset_names = [process_dataset_name(dp) for dp in dataset_paths]

    combined_name = "_".join(dataset_names[:max_names])
    if len(dataset_names) > max_names:
        combined_name += f"_and_{len(dataset_names)-max_names}_more"

    # Add model type if provided
    model_str = model_type if model_type else "unknown_model"

    # Add date
    date_str = datetime.datetime.now().strftime("%Y%m%d")

    return f"{combined_name}_{model_str}_{date_str}_affordance_maps.zarr.zip"


def create_model_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    train_loss: float,
    val_loss: float,
    num_primitives: int,
    input_type: str,
    cfg: Optional[Dict[str, Any]] = None,
    best_val_loss: Optional[float] = None,
    is_final: bool = False
) -> Dict[str, Any]:
    """
    Create a comprehensive model checkpoint with metadata.

    Args:
        model: The model to checkpoint
        optimizer: The optimizer
        scheduler: The learning rate scheduler
        epoch: Current epoch
        train_loss: Training loss
        val_loss: Validation loss
        num_primitives: Number of primitives
        input_type: Input type
        cfg: Configuration dictionary
        best_val_loss: Best validation loss (if applicable)
        is_final: Whether this is the final checkpoint

    Returns:
        Comprehensive checkpoint dictionary
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'num_primitives': num_primitives,
        'input_type': input_type,
        'timestamp': torch.tensor([0.0]).item(),  # Simple timestamp
    }

    if best_val_loss is not None:
        checkpoint['best_val_loss'] = best_val_loss

    if cfg is not None:
        checkpoint['config'] = cfg

    # Add model information
    checkpoint['model_info'] = {
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'model_class': type(model).__name__,
    }

    # Add training information
    checkpoint['training_info'] = {
        'current_epoch': epoch + 1,
        'learning_rate': optimizer.param_groups[0]['lr'],
        'batch_size': cfg.get('batch_size', 'unknown') if cfg else 'unknown',
    }

    if is_final:
        checkpoint['final_stats'] = {
            'final_train_loss': train_loss,
            'final_val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'total_epochs_trained': epoch + 1,
        }

    return checkpoint


def create_wandb_artifact(
    checkpoint: Dict[str, Any],
    name: str,
    artifact_type: str = "model",
    description: str = "",
    metadata: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Create a wandb artifact from a checkpoint.

    Args:
        checkpoint: Checkpoint dictionary
        name: Artifact name
        artifact_type: Type of artifact
        description: Artifact description
        metadata: Additional metadata

    Returns:
        Wandb artifact object

    Note:
        Requires wandb to be installed and imported
    """
    try:
        import wandb

        # Merge checkpoint metadata with provided metadata
        artifact_metadata = {
            'num_primitives': checkpoint.get('num_primitives'),
            'input_type': checkpoint.get('input_type'),
            'epoch': checkpoint.get('epoch', 0) + 1,
            'train_loss': checkpoint.get('train_loss'),
            'val_loss': checkpoint.get('val_loss'),
            'total_parameters': checkpoint.get('model_info', {}).get('total_parameters'),
        }

        if metadata:
            artifact_metadata.update(metadata)

        artifact = wandb.Artifact(
            name=name,
            type=artifact_type,
            description=description,
            metadata=artifact_metadata
        )

        # Add checkpoint file - save to temporary file first
        checkpoint_temp_file = None
        config_temp_file = None

        try:
            with tempfile.NamedTemporaryFile(mode='wb', suffix='.pth', delete=False) as tmp_checkpoint:
                checkpoint_temp_file = tmp_checkpoint.name
                torch.save(checkpoint, checkpoint_temp_file)
                artifact.add_file(checkpoint_temp_file, name=f"{name}.pth")

            # Add config if available
            if 'config' in checkpoint and checkpoint['config']:
                with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as tmp_config:
                    config_temp_file = tmp_config.name
                    yaml.dump(checkpoint['config'], tmp_config)
                    tmp_config.flush()
                    artifact.add_file(config_temp_file, name="config.yaml")

        finally:
            # Clean up temp files
            for temp_file in [checkpoint_temp_file, config_temp_file]:
                if temp_file and os.path.exists(temp_file):
                    try:
                        os.unlink(temp_file)
                    except:
                        pass

        return artifact

    except ImportError:
        raise ImportError("wandb is required to create artifacts")


def load_checkpoint_from_wandb(
    artifact_path: str,
    device: str = "cuda",
    project: Optional[str] = None,
    entity: Optional[str] = None
) -> Dict[str, Any]:
    """
    Load a checkpoint from a wandb artifact.

    Args:
        artifact_path: Path to wandb artifact (format: 'entity/project/artifact_name:version' or 'artifact_name:version')
        device: Device to load the checkpoint to
        project: Wandb project name (if not included in artifact_path)
        entity: Wandb entity name (if not included in artifact_path)

    Returns:
        Loaded checkpoint dictionary

    Raises:
        ImportError: If wandb is not installed
        RuntimeError: If artifact download or checkpoint loading fails
    """
    try:
        import wandb
    except ImportError:
        raise ImportError("wandb is required to load artifacts")

    try:
        # Parse artifact path
        if '/' in artifact_path and ':' in artifact_path:
            # Full path format: entity/project/artifact_name:version
            parts = artifact_path.split('/')
            if len(parts) == 3:
                entity, project, name_version = parts
                artifact_name, version = name_version.split(':')
            else:
                raise ValueError(f"Invalid artifact path format: {artifact_path}")
        elif ':' in artifact_path:
            # Short format: artifact_name:version
            artifact_name, version = artifact_path.split(':')
            if not project or not entity:
                raise ValueError("Must specify project and entity when using short artifact name format")
        else:
            raise ValueError(f"Invalid artifact path format: {artifact_path}")

        # Initialize wandb API
        api = wandb.Api()

        # Get artifact
        artifact = api.artifact(f"{entity}/{project}/{artifact_name}:{version}")

        # Download artifact to temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            download_dir = artifact.download(root=temp_dir)

            # Find checkpoint file in downloaded artifact
            checkpoint_files = list(Path(download_dir).glob("*.pth"))
            if not checkpoint_files:
                raise RuntimeError(f"No checkpoint files found in artifact: {artifact_path}")

            # Use the first checkpoint file found
            checkpoint_path = str(checkpoint_files[0])
            print(f"Loading checkpoint from artifact: {checkpoint_path}")

            # Load the checkpoint
            return torch.load(checkpoint_path, map_location=device)

    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint from wandb artifact {artifact_path}: {e}")


def load_checkpoint_with_wandb_fallback(
    checkpoint_path: str,
    device: str = "cuda",
    wandb_project: Optional[str] = None,
    wandb_entity: Optional[str] = None
) -> Dict[str, Any]:
    """
    Load a checkpoint with fallback to wandb artifacts if local file doesn't exist.

    Args:
        checkpoint_path: Local path or wandb artifact path
        device: Device to load the checkpoint to
        wandb_project: Wandb project name (for artifact fallback)
        wandb_entity: Wandb entity name (for artifact fallback)

    Returns:
        Loaded checkpoint dictionary

    Raises:
        FileNotFoundError: If checkpoint cannot be found locally or in wandb
        RuntimeError: If checkpoint loading fails
    """
    # First try to load as local file
    if Path(checkpoint_path).exists():
        return load_checkpoint(checkpoint_path, device)

    # If local file doesn't exist, try to load from wandb artifact
    print(f"Local checkpoint not found: {checkpoint_path}")
    print("Attempting to load from wandb artifacts...")

    try:
        return load_checkpoint_from_wandb(checkpoint_path, device, wandb_project, wandb_entity)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load checkpoint from both local path and wandb artifacts.\n"
            f"Local path: {checkpoint_path} (not found)\n"
            f"Wandb artifact error: {e}\n"
            f"Please ensure the checkpoint path is correct or provide a valid wandb artifact path."
        )


def zip_zarr_store(store_path: str) -> str:
    """
    Create a zip archive of a zarr store.

    Args:
        store_path: Path to the zarr store

    Returns:
        Path to the created zip file

    Raises:
        FileNotFoundError: If store path doesn't exist
    """
    store_path = Path(store_path)
    if not store_path.exists():
        raise FileNotFoundError(f"Zarr store not found: {store_path}")

    zip_path = f"{store_path}.zip"
    shutil.make_archive(str(store_path), 'zip', str(store_path))
    return zip_path