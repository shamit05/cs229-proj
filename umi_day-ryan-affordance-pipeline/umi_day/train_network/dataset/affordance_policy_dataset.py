"""
Script to extract affordance maps from a trained multi-primitive affordance model for the entire dataset.
This script runs inference on the whole dataset while maintaining sample order,
extracting multi-channel affordance maps corresponding to each frame pair (current+goal).
"""

import os
import shutil
import argparse
import numpy as np
import torch
import zarr
from pathlib import Path
from tqdm import tqdm
import hydra
from omegaconf import DictConfig, OmegaConf
from multiprocessing import Pool, cpu_count


from umi_day.common import import_umi_source
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()
# Wandb imports
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Visualization will be disabled.")

from umi_day.common.replay_buffer import ReplayBuffer
from umi_day.train_network.common.affordance_utils import (
    get_input_channels, normalize_inputs, load_checkpoint,
    extract_model_state_dict, create_output_name
)
from umi_day.train_network.common.affordance_visualization import (
    log_two_primitive_videos_to_wandb
)


def calculate_chunk_stats(args):
    """
    Helper function for parallel statistics calculation.
    Calculates mean, var, min, max for a chunk of affordance maps.
    """
    chunk_data, chunk_start, chunk_end = args
    try:
        # Convert to float64 for stable calculations
        chunk_float64 = chunk_data.astype(np.float64)

        # Calculate all statistics efficiently
        chunk_min = np.nanmin(chunk_float64)
        chunk_max = np.nanmax(chunk_float64)
        chunk_mean = np.nanmean(chunk_float64)
        chunk_var = np.nanvar(chunk_float64)
        chunk_pixels = chunk_data.size

        return {
            'min': chunk_min,
            'max': chunk_max,
            'mean': chunk_mean,
            'var': chunk_var,
            'pixels': chunk_pixels,
            'chunk_start': chunk_start,
            'chunk_end': chunk_end
        }
    except Exception as e:
        print(f"Error processing chunk {chunk_start}-{chunk_end}: {e}")
        return None


def extract_affordance_maps(
    dataset_paths: list[str],
    checkpoint_path: str,
    output_path: str = None,
    batch_size: int = 1024,
    device: str = "cuda",
    cfg: DictConfig = None,
    num_workers: int = 32,
    use_bf16: bool = True,
    num_stats_workers: int = None  # Number of workers for statistics calculation (None = use all CPUs)
):
    """
    Extract multi-channel affordance maps from a trained multi-primitive affordance model for multiple datasets.

    Processes frame pairs (current view + goal view) to generate multi-channel affordance maps
    where each channel corresponds to a different primitive action.

    Args:
        dataset_paths: List of paths to datasets (zarr files)
        checkpoint_path: Path to the trained affordance model checkpoint (local file only)
        output_path: Path to save the combined affordance maps zarr file
        batch_size: Batch size for inference
        device: Device to run inference on
        cfg: Configuration object containing input_type and num_primitives
        num_workers: Number of workers for data loading (0 for single-threaded)
        memory_efficient: Whether to use memory-efficient streaming processing
        max_memory_gb: Maximum memory usage in GB for memory-efficient mode
        use_bf16: Whether to use bfloat16 precision for inference and storage
        num_stats_workers: Number of CPU workers for statistics calculation (None = use all available CPUs)
    """

    if output_path is None:
        model_type = cfg.get('model_type', 'simple')
        output_path = create_output_name(dataset_paths, model_type)

    # Ensure output path has correct extension
    if not output_path.endswith('.zarr.zip'):
        if output_path.endswith('.zarr'):
            output_path = output_path + '.zip'
        else:
            output_path = output_path + '.zarr.zip'
        print(f"Fixed output path extension: {output_path}")

    # Ensure output path is clean - remove if exists from previous run
    if os.path.exists(output_path):
        if os.path.isdir(output_path):
            import shutil
            shutil.rmtree(output_path, ignore_errors=True)
        else:
            os.remove(output_path)
        print(f"Cleaned up existing output at {output_path}")

    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = load_checkpoint(checkpoint_path, device)
    model_state_dict = extract_model_state_dict(checkpoint)

    # Validate and get configuration parameters
    required_params = ['input_type', 'num_primitives']
    for param in required_params:
        if param not in cfg:
            raise ValueError(f"Missing required config parameter: {param}")

    num_primitives = cfg.num_primitives
    if not isinstance(num_primitives, int) or num_primitives <= 0:
        raise ValueError("num_primitives must be a positive integer")
    print(f"Using {num_primitives} primitive channels")

    input_type = cfg.input_type
    if input_type not in ['rgb']:
        raise ValueError(f"Invalid input_type: {input_type}. Must be 'rgb'")

    # Get input channels based on input type - only RGB for now
    in_channels = get_input_channels(input_type)

    print(f"Using input type from config: {input_type} ({in_channels} channels)")

    print(f"Using {num_workers} workers for data loading")


    from umi_day.train_network.model.vision.multi_primitive_unet import MultiPrimitiveUnet, MultiPrimitiveUnetLight
    from umi_day.train_network.model.vision.simple_multi_primitive_unet import SimpleMultiPrimitiveUnet, SimpleMultiPrimitiveUnetLight
    from umi_day.train_network.model.vision.improved_multi_primitive_unet import ImprovedMultiPrimitiveUnet, ImprovedMultiPrimitiveUnetLight
    from umi_day.train_network.model.vision.dinov3_dense_predictor_transformer import DinoV3DensePredictorTransformer
    # Create multi-primitive UNet model
    model_type = cfg.get('model_type', 'simple')  # 'simple', 'original', 'improved', 'dinov3_dpt'
    
    if model_type == 'dinov3_dpt':
        # Use DINOv3 Dense Predictor Transformer architecture
        affordance_model = DinoV3DensePredictorTransformer(
            in_channels=in_channels,
            out_channels=num_primitives,
            dinov3_model=cfg.get('dinov3_model', 'facebook/dinov3-vitb16-pretrain-lvd1689m'),
            d_model=cfg.get('d_model', 768),
            num_heads=cfg.get('num_heads', 12),
            num_decoder_layers=cfg.get('num_decoder_layers', 6),
            dim_feedforward=cfg.get('dim_feedforward', 3072),
            dropout=cfg.get('dropout_rate', 0.1),
            input_size=cfg.get('input_size', (224, 224)),
            freeze_dinov3=cfg.get('freeze_dinov3', True),
            use_positional_encoding=cfg.get('use_positional_encoding', True),
            use_cross_attention=cfg.get('use_cross_attention', True),
            multi_scale_output=cfg.get('multi_scale_output', False),
            feature_fusion_strategy=cfg.get('feature_fusion_strategy', 'concat')
        )
    elif model_type == 'simple':
        # Use our new simple architecture
        if cfg.get('use_lightweight_model', False):
            affordance_model = SimpleMultiPrimitiveUnetLight(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 32),
                depth=cfg.get('depth', 3)
            )
        else:
            affordance_model = SimpleMultiPrimitiveUnet(
                in_channels=in_channels,
                out_channels=num_primitives
            )
    elif model_type == 'improved':
        # Use improved architecture with advanced features
        if cfg.get('use_lightweight_model', False):
            affordance_model = ImprovedMultiPrimitiveUnetLight(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 32),
                depth=cfg.get('depth', 3),
                dropout_rate=cfg.get('dropout_rate', 0.1)
            )
        else:
            affordance_model = ImprovedMultiPrimitiveUnet(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 64),
                depth=cfg.get('depth', 4),
                dropout_rate=cfg.get('dropout_rate', 0.1),
                use_attention=cfg.get('use_attention', True),
                use_multi_scale=cfg.get('use_multi_scale', True),
                use_dense_connections=cfg.get('use_dense_connections', True)
            )
    else:
        # Use original architecture
        if cfg.get('use_lightweight_model', False):
            affordance_model = MultiPrimitiveUnetLight(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 32),
                depth=cfg.get('depth', 3)
            )
        else:
            affordance_model = MultiPrimitiveUnet(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 64),
                depth=cfg.get('depth', 4),
                dropout_rate=cfg.get('dropout_rate', 0.1),
                use_attention=cfg.get('use_attention', True)
            )

    affordance_model.load_state_dict(model_state_dict)
    affordance_model.to(device)
    affordance_model.eval()

    # Set model precision based on use_bf16 flag
    if use_bf16:
        print("Using bfloat16 precision for inference")
        affordance_model = affordance_model.to(torch.bfloat16)
    else:
        print("Using float32 precision for inference")

    # Get model dtype for consistent processing
    model_dtype = next(affordance_model.parameters()).dtype
    print(f"Model dtype: {model_dtype}")
    
    # Process each dataset
    all_affordance_maps = []
    all_episode_lengths = []
    all_episode_start_indices = []
    
    total_frames_processed = 0
    
    # Get image dimensions from first dataset
    print(f"Loading first dataset to determine dimensions...")
    replay_buffer = ReplayBuffer.copy_from_store(
        zarr.ZipStore(dataset_paths[0], mode='r'),
        zarr.MemoryStore()
    )
    
    # Find appropriate image keys - only RGB for now
    rgb_keys = [k for k in replay_buffer.keys()
               if 'rgb' in k.lower() or k.endswith('_rgb')]
    if not rgb_keys:
        rgb_keys = ['camera0_main_rgb']
    rgb_key = rgb_keys[0]
    image_key = rgb_key
    
    image_shape = replay_buffer[image_key].shape
    H, W = image_shape[1], image_shape[2]

    # Create output zarr store with the flat structure policy training expects
    print(f"Creating output zarr store at {output_path}")
    try:
        # Use DirectoryStore for initial creation (faster than ZipStore for incremental writes)
        temp_dir = output_path.replace('.zarr.zip', '_temp.zarr')
        temp_store = zarr.DirectoryStore(temp_dir)
        root = zarr.group(store=temp_store, overwrite=True)
    except Exception as e:
        raise RuntimeError(f"Failed to create zarr store at {output_path}: {e}")

    # Define storage dtype for later use
    storage_dtype = np.float32 if not use_bf16 else np.float16

    # Process each dataset using MultiPrimitiveTrainDataset for consistency
    from umi_day.train_network.dataset.multi_primitive_train_dataset import MultiPrimitiveTrainDataset

    affordance_model.eval()

    print(f"Loading dataset without augmentation for extraction...")

    # COLLECT ALL AFFORDANCE MAPS FIRST (before any zarr operations)
    all_affordance_maps = None  # Single collection

    for dataset_idx, dataset_path in enumerate(dataset_paths):
        print(f"Processing dataset {dataset_idx+1}/{len(dataset_paths)}: {dataset_path}")

        # Create dataset using the same approach as training for consistency
        dataset = MultiPrimitiveTrainDataset(
            dataset_path=dataset_path,
            input_type=input_type,
            validation=False,
            validation_ratio=0.0,  # Use all data for extraction
            repeat=1,
            seed=42,
            goal_sampling_strategy='episode_random',
            num_primitives=num_primitives,  # Expected number of primitives
            cfg=cfg  # Pass config for any augmentation settings
        )

        dataset_start_idx = total_frames_processed
        total_pairs = len(dataset)
        print(f"Processing {total_pairs} frame pairs")

        # Create dataloader with optimized settings for better hardware utilization
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,  # Use the parameter passed to function
            pin_memory=True,  # Enable for faster GPU transfer
            persistent_workers=True,  # Keep workers alive between iterations
            prefetch_factor=4 if num_workers > 0 else 2  # Aggressive prefetching
        )

        # Process in batches - COLLECT in memory, maximum throughput mode
        dataset_affordance_maps = []
        with torch.no_grad():
            for batch_idx, (inputs, _) in enumerate(tqdm(dataloader, desc=f"Dataset {dataset_idx+1}")):
                # Normalize inputs based on input type
                inputs = normalize_inputs(inputs, input_type)

                # Ensure correct dtype and move to device
                inputs = inputs.to(model_dtype).to(device)

                # Get multi-channel affordance maps from model
                outputs = affordance_model(inputs)

                # Convert multi-channel affordance maps to numpy [batch, num_primitives, H, W]
                # Convert to target dtype for storage if needed
                if use_bf16:
                    outputs_bf16 = outputs.to(torch.float16)
                    affordance_maps_np = outputs_bf16.cpu().numpy()
                else:
                    affordance_maps_np = outputs.cpu().numpy()
                dataset_affordance_maps.append(affordance_maps_np)

        # Concatenate all affordance maps for this dataset
        dataset_affordance_maps = np.concatenate(dataset_affordance_maps, axis=0)

        # Validate data
        if dataset_affordance_maps.shape[1:] != (num_primitives, H, W):
            raise ValueError(f"Unexpected affordance map shape: {dataset_affordance_maps.shape}, expected (N, {num_primitives}, {H}, {W})")

        # Append to single collection
        if all_affordance_maps is None:
            all_affordance_maps = dataset_affordance_maps
        else:
            all_affordance_maps = np.concatenate([all_affordance_maps, dataset_affordance_maps], axis=0)

        # Record metadata - use actual pairs processed
        dataset_length = total_pairs
        all_episode_lengths.append(dataset_length)
        all_episode_start_indices.append(dataset_start_idx)
        total_frames_processed += dataset_length

        print(f"  Dataset {dataset_idx+1}: collected {dataset_affordance_maps.shape[0]} frames, total: {all_affordance_maps.shape[0]}")

    print(f"\nCollected all {all_affordance_maps.shape[0]} affordance maps from {len(dataset_paths)} datasets")

    # CALCULATE GLOBAL NORMALIZATION (in parallel using all CPU cores)
    print("\nCalculating global normalization statistics...")

    # Use joblib for easier parallelization
    from joblib import Parallel, delayed

    def parallel_normalize_chunk(chunk):
        """Normalize a chunk of data using global statistics"""
        chunk_float64 = chunk.astype(np.float64)
        if global_std < 1e-8:
            return np.full(chunk.shape, 0.5, dtype=storage_dtype)
        else:
            standardized = (chunk_float64 - global_mean) / global_std
            standardized = np.clip(standardized, -4.0, 4.0)
            return ((standardized + 4.0) / 8.0).astype(storage_dtype)

    # First pass: calculate global statistics (can be done in parallel)
    print(f"  First pass: calculating statistics...")
    chunk_size = 500
    n_chunks = (len(all_affordance_maps) + chunk_size - 1) // chunk_size

    # Calculate statistics for each chunk in parallel
    chunk_stats = Parallel(n_jobs=-1)(
        delayed(lambda x: (float(np.nanmin(x.astype(np.float64))),
                          float(np.nanmax(x.astype(np.float64))),
                          float(np.nanmean(x.astype(np.float64))),
                          float(np.nanvar(x.astype(np.float64))),
                          x.size))(all_affordance_maps[i*chunk_size:(i+1)*chunk_size])
        for i in range(n_chunks)
    )

    # Combine statistics
    global_min = float('inf')
    global_max = float('-inf')
    global_sum = 0.0
    global_sum_sq = 0.0
    total_pixels = 0

    for chunk_min, chunk_max, chunk_mean, chunk_var, chunk_pixels in chunk_stats:
        global_min = min(global_min, chunk_min)
        global_max = max(global_max, chunk_max)
        global_sum += chunk_mean * chunk_pixels
        global_sum_sq += (chunk_var + chunk_mean**2) * chunk_pixels
        total_pixels += chunk_pixels

    global_mean = global_sum / total_pixels if total_pixels > 0 else 0.0
    global_var = (global_sum_sq / total_pixels - global_mean**2) if total_pixels > 0 else 0.0
    global_std = np.sqrt(global_var)

    print(f"  Global statistics: mean={global_mean:.4f}, std={global_std:.4f}, min={global_min:.4f}, max={global_max:.4f}")

    # Second pass: normalize in parallel
    print(f"  Second pass: normalizing {all_affordance_maps.shape[0]} frames in parallel...")
    normalized_chunks = Parallel(n_jobs=-1)(
        delayed(parallel_normalize_chunk)(all_affordance_maps[i*chunk_size:(i+1)*chunk_size])
        for i in range(n_chunks)
    )

    # Concatenate normalized chunks
    all_affordance_maps_normalized = np.concatenate(normalized_chunks, axis=0)
    print(f"  Normalization complete. Shape: {all_affordance_maps_normalized.shape}")

    # Transpose from [B, C, H, W] to [B, H, W, C] for consistency with RGB data
    # This matches how images are stored in the replay buffer (channel-last)
    print(f"  Transposing affordance maps from {all_affordance_maps_normalized.shape} to channel-last format...")
    all_affordance_maps_normalized = np.transpose(all_affordance_maps_normalized, (0, 2, 3, 1))
    print(f"  Transposed shape: {all_affordance_maps_normalized.shape}")

    # NOW WRITE TO ZARR (after all normalization is done)
    print("\nWriting normalized affordance maps to zarr...")

    # Create the affordance maps array in zarr with 1-frame chunks to match replay buffer structure
    try:
        final_affordance_maps = root.create_dataset(
            'affordance_maps',
            shape=all_affordance_maps_normalized.shape,
            chunks=(1, H, W, num_primitives),  # Channel-last: (1, H, W, C)
            dtype=storage_dtype,
            compressor=zarr.Blosc(cname='lz4', clevel=5)
        )
    except Exception as e:
        raise RuntimeError(f"Failed to create affordance_maps dataset: {e}")

    # Write all data at once (much faster than incremental writes)
    final_affordance_maps[:] = all_affordance_maps_normalized
    print(f"  Written {all_affordance_maps_normalized.shape[0]} frames to zarr")

    # Clean up memory
    del all_affordance_maps, all_affordance_maps_normalized, normalized_chunks
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()

    # Store global normalization statistics
    stats_dtype = np.float32 if not use_bf16 else np.float16
    root.create_dataset('global_mean', data=np.array([global_mean], dtype=stats_dtype))
    root.create_dataset('global_std', data=np.array([global_std], dtype=stats_dtype))
    root.create_dataset('global_min', data=np.array([global_min], dtype=stats_dtype))
    root.create_dataset('global_max', data=np.array([global_max], dtype=stats_dtype))

    # Store episode metadata for visualization
    episode_lengths = np.array(all_episode_lengths, dtype=np.int32)
    episode_start_indices = np.array(all_episode_start_indices, dtype=np.int32)

    root.create_dataset('episode_lengths', data=episode_lengths)
    root.create_dataset('episode_start_indices', data=episode_start_indices)

    # Store shape and config info as attributes
    root.attrs['image_height'] = H
    root.attrs['image_width'] = W
    root.attrs['total_frames'] = total_frames_processed
    root.attrs['num_episodes'] = len(all_episode_lengths)
    root.attrs['num_datasets'] = len(dataset_paths)
    root.attrs['dataset_paths'] = dataset_paths
    root.attrs['num_primitives'] = num_primitives
    root.attrs['input_type'] = input_type
    root.attrs['storage_precision'] = 'bfloat16' if use_bf16 else 'float32'

    print(f"Extracted and normalized multi-channel affordance maps for {total_frames_processed} frame pairs across {len(all_episode_lengths)} datasets")
    print(f"Each affordance map has {num_primitives} primitive channels")
    print(f"Applied global normalization to [0,1] range")
    print(f"Processed {len(dataset_paths)} datasets")
    print(f"Storage precision: {'float16 (bfloat16 compatible)' if use_bf16 else 'float32'}")

    # Close the temporary directory store first
    root.store.close()

    # Create final zip file
    print(f"\nCreating final zip file at {output_path}")
    try:
        # Directly create zip from temporary directory
        import shutil
        shutil.make_archive(
            base_name=output_path.replace('.zarr.zip', ''),  # Remove .zip extension
            format='zip',
            root_dir=temp_dir,
            base_dir='.'
        )

        # Clean up temporary directory
        shutil.rmtree(temp_dir, ignore_errors=True)

        # Rename to have .zarr.zip extension
        if os.path.exists(output_path):
            os.remove(output_path)
        shutil.move(output_path.replace('.zarr.zip', '.zip'), output_path)

        print(f"Successfully created zip file: {output_path}")
    except Exception as e:
        print(f"Failed to create zip file: {e}")
        # Try to clean up temp dir anyway
        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
        except:
            pass
        raise RuntimeError(f"Failed to create zip file: {e}")

    return output_path


def visualize_affordance_dataset_to_wandb(
    affordance_maps_path: str,
    replay_buffer_path: str,
    tag_prefix: str = "dataset_visualization",
    max_frames: int = None,
    fps: int = 30,
    alpha: float = 0.7,
    colormap: str = 'jet'
):
    """
    Visualize affordance dataset by creating two side-by-side videos for wandb logging.

    Args:
        affordance_maps_path: Path to zarr file containing extracted affordance maps
        replay_buffer_path: Path to zarr file containing original replay buffer
        tag_prefix: Prefix for wandb video tags
        max_frames: Maximum number of frames to process (None for all)
        fps: Frames per second for output videos
        alpha: Transparency for affordance overlay
        colormap: Matplotlib colormap for affordance visualization
    """
    if not WANDB_AVAILABLE:
        print("Warning: wandb not available. Skipping visualization.")
        return

    # Check if wandb is already initialized (to avoid redundant initialization)
    if wandb.run is None:
        print("Warning: wandb not initialized. Cannot log videos without active wandb run.")
        print("Please run with visualization enabled (--cfg-options visualize_dataset=true) and proper logging configuration.")
        return

    print(f"Creating visualization videos for wandb...")
    print(f"  Tag prefix: {tag_prefix}")
    print(f"  Max frames: {max_frames if max_frames else 'all'}")
    print(f"  FPS: {fps}")
    print(f"  Alpha: {alpha}")
    print(f"  Colormap: {colormap}")

    print(f"Loading affordance maps from: {affordance_maps_path}")
    print(f"Loading replay buffer from: {replay_buffer_path}")

    # Load affordance maps using flat structure (policy training expects this)
    affordance_root = zarr.open(zarr.ZipStore(affordance_maps_path, mode='r'))
    affordance_maps = affordance_root['affordance_maps'][:]

    # Load episode metadata (episode start indices for episode boundaries)
    episode_start_indices = None

    try:
        episode_start_indices = affordance_root['episode_start_indices'][:]
        print(f"Loaded episode metadata: {len(episode_start_indices)} episodes")
    except KeyError:
        print("Warning: Episode start indices not found in affordance maps file. Proceeding without episode boundaries.")

    # Load global normalization statistics
    global_min = affordance_root['global_min'][0]
    global_max = affordance_root['global_max'][0]
    print(f"Loaded global normalization stats: min={global_min:.4f}, max={global_max:.4f}")

    # Load replay buffer
    replay_buffer = ReplayBuffer.copy_from_store(
        zarr.ZipStore(replay_buffer_path, mode='r'),
        zarr.MemoryStore()
    )

    # Get RGB frames
    rgb_keys = [k for k in replay_buffer.keys() if 'rgb' in k.lower() or k.endswith('_rgb')]
    if not rgb_keys:
        rgb_keys = ['camera0_main_rgb']
    rgb_key = rgb_keys[0]

    rgb_frames = replay_buffer[rgb_key][:]

    # Ensure we have matching frame counts
    num_frames = min(len(affordance_maps), len(rgb_frames))
    if max_frames:
        num_frames = min(num_frames, max_frames)

    print(f"Processing {num_frames} frames...")
    print(f"Affordance maps shape: {affordance_maps.shape}")
    print(f"RGB frames shape: {rgb_frames.shape}")

    # Check if we have multi-primitive affordance maps
    if len(affordance_maps.shape) == 4:  # (T, num_primitives, H, W)
        num_primitives = affordance_maps.shape[1]
        print(f"Detected multi-primitive affordance maps with {num_primitives} primitives")

        if num_primitives < 2:
            raise ValueError(f"Need at least 2 primitives for side-by-side visualization, got {num_primitives}")
    else:
        raise ValueError(f"Expected multi-primitive affordance maps with shape (T, num_primitives, H, W), got {affordance_maps.shape}")

    # Log videos to wandb using the same approach as training with global normalization
    log_two_primitive_videos_to_wandb(
        rgb_frames=rgb_frames[:num_frames],
        affordance_maps=affordance_maps[:num_frames],
        tag_prefix=tag_prefix,
        fps=fps,
        alpha=alpha,
        colormap=colormap,
        global_min=global_min,
        global_max=global_max,
        episode_start_indices=episode_start_indices
    )


@hydra.main(version_base=None, config_path="../config", config_name="extract_affordance_maps")
def main(cfg: DictConfig):
    """Main function using Hydra configuration."""
    
    # Handle dataset paths (support both single string and list)
    if isinstance(cfg.dataset_paths, str):
        dataset_paths = [cfg.dataset_paths]
    elif isinstance(cfg.dataset_paths, list):
        dataset_paths = cfg.dataset_paths
    else:
        raise ValueError("dataset_paths must be a string or list of strings")
    
    checkpoint_path = cfg.checkpoint_path
    
    # Handle output path
    if cfg.output_path is None:
        model_type = cfg.get('model_type', 'simple')
        output_name = create_output_name(dataset_paths, model_type)
        output_path = Path(cfg.output_base_dir) / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_path = cfg.output_path
    
    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Extracting affordance maps with configuration:")
    print(f"  Datasets: {len(dataset_paths)} total")
    for i, dp in enumerate(dataset_paths, 1):
        print(f"    {i}. {dp}")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Output: {output_path}")
    print(f"  Batch size: {cfg.batch_size}")
    print(f"  Device: {cfg.device}")
    print(f"  Input type: {cfg.input_type}")
    print(f"  Number of primitives: {cfg.num_primitives}")
    print(f"  Precision: {'bfloat16' if cfg.get('use_bf16', True) else 'float32'}")
    print(f"  Visualization enabled: {cfg.get('visualize_dataset', False)}")

    # Initialize wandb if visualization is enabled and configuration is available
    wandb_run = None
    if cfg.get('visualize_dataset', False):
        if not WANDB_AVAILABLE:
            print("\nWarning: Visualization requested but wandb not available. Skipping visualization.")
        elif not hasattr(cfg, 'logging'):
            print("\nWarning: Visualization requested but no logging configuration found. Skipping visualization.")
        else:
            print("\nInitializing wandb for visualization...")
            wandb_config = OmegaConf.to_container(cfg, resolve=True)
            wandb_run = wandb.init(
                project=cfg.logging.project,
                entity=cfg.logging.entity,
                name=cfg.logging.name,
                config=wandb_config,
                tags=cfg.logging.tags,
                notes=cfg.logging.notes,
                mode=cfg.logging.mode
            )
            print(f"✓ Wandb initialized: {cfg.logging.project}/{cfg.logging.name}")

    # Extract affordance maps
    extracted_path = extract_affordance_maps(
        dataset_paths=dataset_paths,
        checkpoint_path=checkpoint_path,
        output_path=str(output_path),
        batch_size=cfg.batch_size,
        device=cfg.device,
        cfg=cfg,  # Pass the config for input_type
        use_bf16=cfg.get('use_bf16', True)
    )

    # Optionally visualize the extracted affordance maps
    if cfg.get('visualize_dataset', False):
        print("\nVisualizing extracted affordance maps...")
        visualize_affordance_dataset_to_wandb(
            affordance_maps_path=extracted_path,
            replay_buffer_path=dataset_paths[0],  # Use first dataset for RGB frames
            tag_prefix="affordance_dataset",
            max_frames=cfg.get('visualize_max_frames', None),
            fps=cfg.get('visualize_fps', 30),
            alpha=cfg.get('visualize_alpha', 0.7),
            colormap=cfg.get('visualize_colormap', 'jet')
        )

    # End wandb run if it was initialized
    if wandb_run is not None:
        print("\nFinishing wandb run...")
        wandb.finish()


if __name__ == "__main__":
    main()