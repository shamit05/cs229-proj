#!/usr/bin/env python3
"""
Simple launcher for standalone affordance training.
Uses pure accelerator without workspace dependencies.
"""

import subprocess
import sys
import os
import argparse
from pathlib import Path


def launch_training(args):
    """Launch standalone affordance training with accelerator."""
    
    # Change to train_network directory
    train_dir = Path(__file__).parent
    os.chdir(train_dir)
    
    # Build accelerator command
    cmd = ["accelerate", "launch"]
    
    # Add GPU configuration
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        gpu_count = len(args.gpus.split(","))
        cmd.extend(["--num_processes", str(gpu_count)])
    else:
        cmd.extend(["--num_processes", str(args.num_processes)])
    
    # Add mixed precision
    if args.mixed_precision:
        cmd.extend(["--mixed_precision", args.mixed_precision])
    
    # Add custom config file support
    if args.config_file:
        cmd.extend([
            "train_affordance_standalone.py", 
            f"--config-name={args.config_file}"
        ])
    else:
        cmd.extend(["train_affordance_standalone.py"])
    
    # Add config overrides
    if args.config_overrides:
        for override in args.config_overrides:
            cmd.append(override)
    
    print("🚀 Launching standalone affordance training...")
    print(f"Command: {' '.join(cmd)}")
    print(f"Working directory: {os.getcwd()}")
    print("⚡ Using pure accelerator (no workspace dependencies)")
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code: {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        sys.exit(0)


def main():
    parser = argparse.ArgumentParser(
        description="Launch standalone affordance training with accelerator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single GPU training
  python launch_affordance_standalone.py

  # Multi-GPU training
  python launch_affordance_standalone.py --gpus 0,1,2

  # Custom config file
  python launch_affordance_standalone.py --config-file my_config --gpus 0,1

  # Custom batch size
  python launch_affordance_standalone.py --override batch_size=64

  # Mixed precision
  python launch_affordance_standalone.py --gpus 0,1,2 --mixed-precision fp16
        """
    )
    
    # GPU configuration
    gpu_group = parser.add_argument_group("GPU Configuration")
    gpu_group.add_argument(
        "--gpus", 
        type=str,
        help="Comma-separated GPU IDs (e.g., '0,1,2'). If not provided, uses --num-processes"
    )
    gpu_group.add_argument(
        "--num-processes", 
        type=int, 
        default=1,
        help="Number of processes to use (default: 1)"
    )
    
    # Performance options
    perf_group = parser.add_argument_group("Performance")
    perf_group.add_argument(
        "--mixed-precision", 
        choices=["no", "fp16", "bf16"],
        help="Mixed precision training"
    )
    
    # Configuration
    config_group = parser.add_argument_group("Configuration")
    config_group.add_argument(
        "--config-file", 
        type=str,
        help="Custom config file name (without .yaml extension)"
    )
    config_group.add_argument(
        "--override", 
        dest="config_overrides",
        action="append",
        help="Config overrides (e.g., 'batch_size=32')"
    )
    
    args = parser.parse_args()
    
    # Validate GPU configuration
    if args.gpus:
        try:
            gpu_ids = [int(x.strip()) for x in args.gpus.split(",")]
            if any(gpu_id < 0 for gpu_id in gpu_ids):
                parser.error("GPU IDs must be non-negative integers")
        except ValueError:
            parser.error("Invalid GPU format. Use comma-separated integers like '0,1,2'")
    
    launch_training(args)


if __name__ == "__main__":
    main()