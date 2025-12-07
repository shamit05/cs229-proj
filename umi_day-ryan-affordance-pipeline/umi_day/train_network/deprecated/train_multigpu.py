#!/usr/bin/env python3
"""
Multi-GPU training script for affordance training.
Supports both DataParallel and DistributedDataParallel.
"""

import os
import sys
import torch
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf
import hydra
from hydra import compose, initialize_config_dir
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

def run_distributed(cfg: DictConfig, world_size: int, rank: int):
    """Run distributed training on a single process."""
    # Update config for this specific process
    cfg.world_size = world_size
    cfg.local_rank = rank
    
    # Import and run training
    from umi_day.train_network.train_affordance import train
    train(cfg)

def launch_distributed(cfg: DictConfig, world_size: int):
    """Launch distributed training across multiple processes."""
    print(f"Launching distributed training with {world_size} GPUs...")
    mp.spawn(run_distributed, args=(world_size, ), nprocs=world_size, join=True)

@hydra.main(version_base=None, config_path="config", config_name="train_affordance")
def main(cfg: DictConfig):
    """Main entry point for multi-GPU training."""
    
    # Handle GPU selection
    if cfg.gpu_ids is not None:
        if isinstance(cfg.gpu_ids, str):
            gpu_ids = [int(x) for x in cfg.gpu_ids.split(',')]
        else:
            gpu_ids = cfg.gpu_ids
        print(f"Using specific GPUs: {gpu_ids}")
    else:
        gpu_ids = None
        print("Using all available GPUs")
    
    # Set visible devices
    if gpu_ids is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpu_ids))
        cfg.gpu_ids = list(range(len(gpu_ids)))  # Renumber for DataParallel
    
    # Check available GPUs
    available_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {available_gpus}")
    
    if available_gpus > 1 and cfg.get('use_distributed', False):
        # Use DistributedDataParallel
        launch_distributed(cfg, available_gpus)
    else:
        # Use DataParallel or single GPU/CPU
        from umi_day.train_network.train_affordance import train
        train(cfg)

if __name__ == "__main__":
    main()