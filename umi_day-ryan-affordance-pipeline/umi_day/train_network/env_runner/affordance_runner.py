"""
Dummy environment runner for affordance training.
Used for validation and testing during training.
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
import logging


class AffordanceRunner(BaseImageRunner):
    """
    Dummy runner for affordance training validation.
    Since affordance prediction is a supervised learning task,
    this runner just provides a placeholder for the workspace.
    """
    
    def __init__(self, 
                 output_dir: str,
                 **kwargs):
        super().__init__(output_dir)
        self.output_dir = output_dir
        logging.info(f"Initialized AffordanceRunner with output_dir: {output_dir}")
        
    def run(self, policy, n_steps: int = 1):
        """
        Run policy evaluation (dummy implementation).
        
        Args:
            policy: The policy to evaluate
            n_steps: Number of evaluation steps
            
        Returns:
            Dict with dummy results
        """
        # For affordance prediction, we don't need actual environment interaction
        # Just return dummy metrics
        return {
            'test_mean_score': 0.0,
            'test_std_score': 0.0,
            'test_mean_loss': 0.0,
            'test_std_loss': 0.0
        }
        
    def get_obs(self):
        """Get current observation (dummy)."""
        return None
        
    def get_goal(self):
        """Get current goal (dummy)."""
        return None
        
    def reset(self):
        """Reset environment (dummy)."""
        return None
        
    def close(self):
        """Close environment (dummy)."""
        pass