#!/usr/bin/env python3
"""
Simple launcher script for affordance training with accelerator support.
Provides both workspace and legacy training options.
"""

import subprocess
import sys
import os
import argparse
from pathlib import Path


def launch_training(args):
    """Launch affordance training with accelerator."""
    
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
    
    # Add multi-node support
    if args.machine_rank is not None:
        cmd.extend(["--machine_rank", str(args.machine_rank)])
    if args.num_machines:
        cmd.extend(["--num_machines", str(args.num_machines)])
    
    # Choose training script
    if args.use_workspace:
        cmd.extend(["workspace/train_affordance_workspace.py", "--config-name=train_affordance_workspace"])
    else:
        cmd.extend(["train_affordance.py", "--config-name=train_affordance"])
    
    # Add config overrides
    if args.config_overrides:
        for override in args.config_overrides:
            cmd.append(override)
    
    # Add debug flag
    if args.debug:
        cmd.append("training.debug=true")
    
    # Add custom config file
    if args.config_file:
        if args.use_workspace:
            cmd[-1] = f"--config-name={args.config_file}"
        else:
            cmd[-1] = f"--config-name={args.config_file}"
    
    print("🚀 Launching affordance training...")
    print(f"Command: {' '.join(cmd)}")
    print(f"Working directory: {os.getcwd()}")
    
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
        description="Launch affordance training with accelerator support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single GPU training (workspace pattern)
  python launch_affordance_training.py

  # Multi-GPU training (workspace pattern)
  python launch_affordance_training.py --gpus 0,1,2

  # Legacy training
  python launch_affordance_training.py --legacy

  # Custom config with overrides
  python launch_affordance_training.py --config-file my_config --gpus 0,1

  # Debug mode
  python launch_affordance_training.py --debug

  # Custom batch size
  python launch_affordance_training.py --override dataloader.batch_size=64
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
    
    # Training mode
    mode_group = parser.add_argument_group("Training Mode")
    mode_group.add_argument(
        "--workspace", 
        action="store_true", 
        dest="use_workspace",
        help="Use workspace pattern (default)"
    )
    mode_group.add_argument(
        "--legacy", 
        action="store_false", 
        dest="use_workspace",
        help="Use legacy training script"
    )
    mode_group.add_argument(
        "--debug", 
        action="store_true",
        help="Enable debug mode"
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
        help="Config overrides (e.g., 'dataloader.batch_size=32')"
    )
    
    # Performance options
    perf_group = parser.add_argument_group("Performance")
    perf_group.add_argument(
        "--mixed-precision", 
        choices=["no", "fp16", "bf16"],
        help="Mixed precision training"
    )
    
    # Multi-node training
    node_group = parser.add_argument_group("Multi-node Training")
    node_group.add_argument(
        "--machine-rank", 
        type=int,
        help="Machine rank for multi-node training"
    )
    node_group.add_argument(
        "--num-machines", 
        type=int,
        help="Number of machines for multi-node training"
    )
    
    parser.set_defaults(use_workspace=True)
    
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