"""
Affordance U-Net model for workspace integration following UMI pattern.
Implements a diffusion policy for affordance prediction using U-Net architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusion_policy.policy.base_policy import BasePolicy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.vision.timm_obs_encoder import TimmObsEncoder
from typing import Dict, List, Optional, Tuple, Union
from omegaconf import DictConfig
import numpy as np


class AffordanceUNetPolicy(BasePolicy):
    """
    Diffusion policy for affordance prediction using U-Net architecture.
    Takes RGB/depth inputs and predicts affordance heatmaps.
    """
    
    def __init__(self, 
                 shape_meta: dict,
                 noise_scheduler,
                 obs_encoder: DictConfig,
                 horizon: int,
                 n_action_steps: int,
                 num_inference_steps: int = 16,
                 obs_as_global_cond: bool = True,
                 diffusion_step_embed_dim: int = 128,
                 down_dims: List[int] = [256, 512, 1024],
                 kernel_size: int = 5,
                 n_groups: int = 8,
                 cond_predict_scale: bool = True,
                 input_pertub: float = 0.1,
                 **kwargs):
        super().__init__()
        
        self.shape_meta = shape_meta
        self.horizon = horizon
        self.n_action_steps = n_action_steps
        self.num_inference_steps = num_inference_steps
        self.obs_as_global_cond = obs_as_global_cond
        
        # Extract observation and action shapes
        obs_shape_meta = shape_meta['obs']
        action_shape_meta = shape_meta['action']
        
        # Get input channels from observation shape
        self.input_channels = 0
        for key, meta in obs_shape_meta.items():
            if key.startswith('camera') and 'depth' not in key:
                # RGB input
                self.input_channels += 3
            elif key.startswith('camera') and 'depth' in key:
                # Depth input
                self.input_channels += 1
        
        # Action/output channels (affordance heatmap)
        self.output_channels = np.prod(action_shape_meta['shape'])
        
        # Observation encoder
        self.obs_encoder = obs_encoder
        
        # Create noise scheduler
        self.noise_scheduler = noise_scheduler
        
        # Create conditional U-Net for diffusion
        self.model = ConditionalUnet1D(
            input_dim=self.output_channels,
            global_cond_dim=self.obs_encoder.output_dim if obs_as_global_cond else None,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )
        
        self.input_pertub = input_pertub
        self.normalizer = None
        
    def set_normalizer(self, normalizer):
        self.normalizer = normalizer
        self.obs_encoder.set_normalizer(normalizer)
        
    def compute_loss(self, batch):
        """
        Compute training loss for affordance prediction.
        
        Args:
            batch: Dictionary containing:
                - obs: Dict of observation tensors
                - action: Target affordance heatmaps
                
        Returns:
            loss: Scalar tensor
        """
        # Normalize observations
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]
        
        # Encode observations
        obs_features = self.obs_encoder(nobs)
        
        # Flatten actions for diffusion
        target = nactions.reshape(batch_size, horizon, -1)
        
        # Sample noise
        noise = torch.randn(target.shape, device=target.device)
        
        # Sample timesteps
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (batch_size,), device=target.device
        ).long()
        
        # Add noise to targets
        noisy_target = self.noise_scheduler.add_noise(
            target, noise, timesteps)
        
        # Predict noise
        pred_noise = self.model(
            sample=noisy_target,
            timestep=timesteps,
            global_cond=obs_features if self.obs_as_global_cond else None
        )
        
        # Compute loss
        loss = F.mse_loss(pred_noise, noise)
        
        return loss
        
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Predict affordance heatmap from observations.
        
        Args:
            obs_dict: Dictionary of observation tensors
            
        Returns:
            Dict containing predicted affordance heatmaps
        """
        # Normalize observations
        nobs = self.normalizer.normalize(obs_dict)
        
        # Encode observations
        obs_features = self.obs_encoder(nobs)
        
        # Initialize random noise
        batch_size = obs_features.shape[0]
        shape = (batch_size, self.horizon, self.output_channels)
        action_pred = torch.randn(shape, device=obs_features.device)
        
        # Set scheduler timesteps
        self.noise_scheduler.set_timesteps(self.num_inference_steps)
        
        # Diffusion denoising
        for t in self.noise_scheduler.timesteps:
            # Predict noise
            noise_pred = self.model(
                sample=action_pred,
                timestep=t.unsqueeze(0).repeat(batch_size),
                global_cond=obs_features if self.obs_as_global_cond else None
            )
            
            # Compute previous sample
            action_pred = self.noise_scheduler.step(
                noise_pred, t, action_pred).prev_sample
        
        # Reshape back to original action format
        action_pred = action_pred.reshape(batch_size, self.horizon, *self.shape_meta['action']['shape'])
        
        # Denormalize
        action_pred = self.normalizer['action'].unnormalize(action_pred)
        
        return {
            'action': action_pred
        }
        
    def forward(self, obs_dict):
        """Forward pass wrapper for predict_action."""
        return self.predict_action(obs_dict)
        
    def get_optim_params(self):
        """Return parameters for optimizer."""
        return self.parameters()
        
    def reset(self):
        """Reset policy state (no-op for this model)."""
        pass