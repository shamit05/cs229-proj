#!/usr/bin/env python3
"""
Simple script to train a UNet diffusion policy on dummy data.
This script uses RGB images, binary masks, and proprioception data.

Usage:
    python train_dummy_unet.py
"""

import sys
import os
import pathlib

# Add the project root to the path
ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
sys.path.append(ROOT_DIR)

from umi_day.common import import_umi_source
import hydra
from omegaconf import OmegaConf
import pathlib
from diffusion_policy.workspace.base_workspace import BaseWorkspace

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath('config')),
    config_name="train_dummy_unet"
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)

    print("=" * 60)
    print("Training UNet Diffusion Policy on Dummy Data")
    print("=" * 60)
    print(f"Configuration: {cfg.name}")
    print(f"Task: {cfg.task_name}")
    print(f"Epochs: {cfg.training.num_epochs}")
    print(f"Batch size: {cfg.dataloader.batch_size}")
    print(f"Learning rate: {cfg.optimizer.lr}")
    print("=" * 60)

    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

if __name__ == "__main__":
    main() 