#!/usr/bin/env python3
"""
Simple script to check affordance and depth data ranges from UmiAffordanceTaskDataset.
Prints the value ranges for affordance maps and depth data.
"""

import argparse
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, DictConfig
from datetime import datetime

from umi_day.train_network.dataset.umi_affordance_task_dataset import UmiAffordanceTaskDataset
from umi_day.train_network.model.language.language_embedding import LanguageEmbedding

# ---------------------------------------------------------------------
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt))

parser = argparse.ArgumentParser(description="Check affordance and depth ranges")
parser.add_argument("--rb", required=True, help="Replay-buffer .zarr.zip")
parser.add_argument("--am", required=False, help="Affordance maps .zarr file (optional)")
parser.add_argument("--cfg-root", required=True, help="Hydra *root* config directory")
parser.add_argument("--workspace-yaml", default="umi_policy.yaml", help="Top-level yaml to compose")
parser.add_argument("--num-samples", type=int, default=3, help="Number of samples to check")

args = parser.parse_args()

# ---------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------
with initialize_config_dir(config_dir=args.cfg_root, version_base=None):
    cfg: DictConfig = compose(
        config_name=args.workspace_yaml,
        overrides=[f"task.dataset_path={args.rb}"],
    )
OmegaConf.resolve(cfg)

shape_meta = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
shape_meta["obs"].pop("task_language", None)

print("Building UmiAffordanceTaskDataset...")
ds = UmiAffordanceTaskDataset(
    shape_meta=shape_meta,
    dataset_path=args.rb,
    language_embedding=LanguageEmbedding("sentence-transformers/sentence-t5-base"),
    include_labels=False,
    sample_type="episode",
    affordance_path=args.am if args.am else None,
)

print(f"Dataset length: {len(ds)}")
print(f"Affordance keys: {ds.affordance_keys}")
print(f"Depth keys: {ds.depth_keys}")

# ---------------------------------------------------------------------
# Print ranges
# ---------------------------------------------------------------------
def get_ranges(dataset, num_samples=3):
    """Get value ranges for affordance and depth data"""
    results = {'affordance': [], 'depth': []}
    
    samples_to_check = min(num_samples, len(dataset))
    print(f"\nChecking ranges for {samples_to_check} samples...")
    
    for i in range(samples_to_check):
        try:
            sample = dataset[i]
            obs = sample['obs']
            
            # Affordance ranges
            for key in dataset.affordance_keys:
                if key in obs:
                    data = obs[key]
                    if isinstance(data, torch.Tensor):
                        data = data.numpy()
                    
                    # Handle shape: get min/max across all dimensions
                    min_val = float(np.min(data))
                    max_val = float(np.max(data))
                    mean_val = float(np.mean(data))
                    
                    results['affordance'].append({
                        'sample': i,
                        'key': key,
                        'min': min_val,
                        'max': max_val,
                        'mean': mean_val
                    })
            
            # Depth ranges
            for key in dataset.depth_keys:
                if key in obs:
                    data = obs[key]
                    if isinstance(data, torch.Tensor):
                        data = data.numpy()
                    
                    # Handle shape: get min/max across all dimensions
                    min_val = float(np.min(data))
                    max_val = float(np.max(data))
                    mean_val = float(np.mean(data))
                    
                    results['depth'].append({
                        'sample': i,
                        'key': key,
                        'min': min_val,
                        'max': max_val,
                        'mean': mean_val
                    })
                        
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
    
    return results

# Get and print ranges
ranges = get_ranges(ds, args.num_samples)

if ranges['affordance']:
    print("\n=== Affordance Data Ranges ===")
    aff_mins = [r['min'] for r in ranges['affordance']]
    aff_maxs = [r['max'] for r in ranges['affordance']]
    aff_means = [r['mean'] for r in ranges['affordance']]
    
    print(f"Overall: [{min(aff_mins):.4f}, {max(aff_maxs):.4f}], mean={np.mean(aff_means):.4f}")
    for r in ranges['affordance']:
        print(f"  Sample {r['sample']}: [{r['min']:.4f}, {r['max']:.4f}], mean={r['mean']:.4f}")

if ranges['depth']:
    print("\n=== Depth Data Ranges ===")
    depth_mins = [r['min'] for r in ranges['depth']]
    depth_maxs = [r['max'] for r in ranges['depth']]
    depth_means = [r['mean'] for r in ranges['depth']]
    
    print(f"Overall: [{min(depth_mins):.4f}, {max(depth_maxs):.4f}], mean={np.mean(depth_means):.4f}")
    for r in ranges['depth']:
        print(f"  Sample {r['sample']}: [{r['min']:.4f}, {r['max']:.4f}], mean={r['mean']:.4f}")

# Also check raw replay buffer data if available
print("\n=== Raw Replay Buffer Data ===")
try:
    if hasattr(ds, 'replay_buffer'):
        # Check depth in replay buffer
        if 'camera0_main_depth' in ds.replay_buffer.data:
            raw_depth = ds.replay_buffer.data['camera0_main_depth'][:]
            print(f"Raw depth: [{float(np.min(raw_depth)):.4f}, {float(np.max(raw_depth)):.4f}], mean={float(np.mean(raw_depth)):.4f}")
        else:
            print("No raw depth data in replay buffer")
            
        # Check affordance in replay buffer (if available)
        if any('affordance' in key for key in ds.replay_buffer.data.keys()):
            for key in ds.replay_buffer.data.keys():
                if 'affordance' in key:
                    raw_aff = ds.replay_buffer.data[key][:]
                    print(f"Raw {key}: [{float(np.min(raw_aff)):.4f}, {float(np.max(raw_aff)):.4f}], mean={float(np.mean(raw_aff)):.4f}")
        else:
            print("No raw affordance data in replay buffer")
            
except Exception as e:
    print(f"Could not access raw replay buffer data: {e}")

print("\nDone.")