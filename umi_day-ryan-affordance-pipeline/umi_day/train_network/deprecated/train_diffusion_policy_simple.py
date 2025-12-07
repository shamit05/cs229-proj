#!/usr/bin/env python3

import sys
import os
import pathlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import hydra
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
import copy
import numpy as np

# Add the project root to the path
ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
sys.path.append(ROOT_DIR)

from umi_day.common import import_umi_source
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.pytorch_util import dict_apply
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

class SimpleDiffusionTrainer:
    def __init__(self, config_path="config/task_simple.yaml", device=None):
        # Load config
        self.config = OmegaConf.load(config_path)
        
        # Set device
        self.device = device or self.config.training.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
            print("CUDA not available, using CPU")
        
        # Get shape meta from config
        self.shape_meta = self.config.shape_meta
        
        # Parse shapes from shape_meta
        self._parse_shape_meta()
        
        # Initialize components
        self._init_obs_encoder()
        self._init_diffusion_model()
        self._init_optimizer()
        
    def _parse_shape_meta(self):
        """Parse shapes from shape_meta for better flexibility."""
        # Parse action shape
        action_shape = self.shape_meta['action']['shape']
        assert len(action_shape) == 1
        self.action_dim = action_shape[0]
        self.action_horizon = self.shape_meta['action'].get('horizon', 16)
        
        # Parse observation shapes
        obs_shape_meta = self.shape_meta['obs']
        self.obs_keys = list(obs_shape_meta.keys())
        self.obs_shape_map = {}
        self.obs_type_map = {}
        self.obs_horizon_map = {}
        
        for key, attr in obs_shape_meta.items():
            shape = tuple(attr['shape'])
            obs_type = attr.get('type', 'low_dim')
            horizon = attr.get('horizon', 1)
            
            self.obs_shape_map[key] = shape
            self.obs_type_map[key] = obs_type
            self.obs_horizon_map[key] = horizon
            
        print(f"Parsed shapes:")
        print(f"  Action: dim={self.action_dim}, horizon={self.action_horizon}")
        print(f"  Observations: {self.obs_keys}")
        for key in self.obs_keys:
            print(f"    {key}: shape={self.obs_shape_map[key]}, type={self.obs_type_map[key]}, horizon={self.obs_horizon_map[key]}")
        
    def _init_obs_encoder(self):
        """Initialize the observation encoder for RGB, mask, and low-dim data."""
        # Use the TimmObsEncoder that supports mask type
        from umi_day.train_network.model.vision.timm_obs_encoder import TimmObsEncoder
        
        encoder_config = self.config.model.obs_encoder
        self.obs_encoder = TimmObsEncoder(
            shape_meta=self.shape_meta,
            model_name=encoder_config.model_name,
            pretrained=encoder_config.pretrained,
            frozen=encoder_config.frozen,
            global_pool=encoder_config.global_pool,
            eval_transforms=None,
            use_group_norm=encoder_config.use_group_norm,
            share_rgb_model=encoder_config.share_rgb_model,
            imagenet_norm=encoder_config.imagenet_norm,
            feature_aggregation=encoder_config.feature_aggregation,
            downsample_ratio=encoder_config.downsample_ratio,
            position_encording=encoder_config.position_encording,
            use_vision_norm=encoder_config.use_vision_norm,
            mask_model_name=encoder_config.mask_model_name,
            mask_output_dim=encoder_config.mask_output_dim
        ).to(self.device)
        
        # Get feature dimension from encoder output shape
        self.obs_feature_dim = np.prod(self.obs_encoder.output_shape())
        print(f"Observation feature dimension: {self.obs_feature_dim}")
        
    def _init_diffusion_model(self):
        """Initialize the diffusion model."""
        # Create noise scheduler
        scheduler_config = self.config.model.noise_scheduler
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=scheduler_config.num_train_timesteps,
            beta_start=scheduler_config.beta_start,
            beta_end=scheduler_config.beta_end,
            beta_schedule=scheduler_config.beta_schedule,
            clip_sample=scheduler_config.clip_sample,
            set_alpha_to_one=scheduler_config.set_alpha_to_one,
            steps_offset=scheduler_config.steps_offset,
            prediction_type=scheduler_config.prediction_type
        )
        
        # Create UNet model with proper dimensions
        model_config = self.config.model.diffusion_model
        self.model = ConditionalUnet1D(
            input_dim=self.action_dim,
            local_cond_dim=None,
            global_cond_dim=self.obs_feature_dim,  # Use actual feature dimension
            diffusion_step_embed_dim=model_config.diffusion_step_embed_dim,
            down_dims=model_config.down_dims,
            kernel_size=model_config.kernel_size,
            n_groups=model_config.n_groups,
            cond_predict_scale=model_config.cond_predict_scale
        ).to(self.device)
        
        # Create mask generator
        self.mask_generator = LowdimMaskGenerator(
            action_dim=self.action_dim,
            obs_dim=0,  # Global conditioning
            max_n_obs_steps=2,
            fix_obs_steps=True,
            action_visible=False
        )
        
        # Create normalizer
        self.normalizer = LinearNormalizer()
        
        # Initialize normalizer with dummy data to set up the parameters
        self._init_normalizer()
        
        print(f"Vision params: {sum(p.numel() for p in self.obs_encoder.parameters()):,}")
        print(f"Diffusion params: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def _init_normalizer(self):
        """Initialize the normalizer with proper parameters based on shape_meta."""
        from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer
        
        # Create dummy data to compute normalization stats
        batch_size = 100
        
        # Dummy observations (on the correct device)
        dummy_obs = {}
        for key in self.obs_keys:
            shape = self.obs_shape_map[key]
            horizon = self.obs_horizon_map[key]
            obs_type = self.obs_type_map[key]
            
            if obs_type == 'rgb':
                # RGB images: normalize to [0, 1] range
                dummy_obs[key] = torch.rand(batch_size, horizon, *shape, device=self.device)
            elif obs_type == 'mask':
                # Binary masks: keep as is
                dummy_obs[key] = torch.randint(0, 2, (batch_size, horizon, *shape), device=self.device).float()
            elif obs_type == 'low_dim':
                # Low-dim data: random normal
                dummy_obs[key] = torch.randn(batch_size, horizon, *shape, device=self.device)
        
        # Dummy actions (on the correct device)
        dummy_actions = torch.randn(batch_size, self.action_horizon, self.action_dim, device=self.device)
        
        # Compute stats for each observation field
        for key, data in dummy_obs.items():
            obs_type = self.obs_type_map[key]
            shape = self.obs_shape_map[key]
            
            if obs_type == 'rgb':
                # RGB images: normalize to [0, 1] range
                scale = torch.ones(shape[0], device=self.device)  # scale per channel
                offset = torch.zeros(shape[0], device=self.device)
                stats = {
                    'min': torch.zeros(shape[0], device=self.device),
                    'max': torch.ones(shape[0], device=self.device),
                    'mean': torch.ones(shape[0], device=self.device) * 0.5,
                    'std': torch.ones(shape[0], device=self.device) * 0.5
                }
            elif obs_type == 'mask':
                # Binary masks: keep as is
                scale = torch.ones(shape[0], device=self.device)
                offset = torch.zeros(shape[0], device=self.device)
                stats = {
                    'min': torch.zeros(shape[0], device=self.device),
                    'max': torch.ones(shape[0], device=self.device),
                    'mean': torch.ones(shape[0], device=self.device) * 0.5,
                    'std': torch.ones(shape[0], device=self.device) * 0.5
                }
            elif obs_type == 'low_dim':
                # Low-dim data: normalize based on actual stats
                # For low_dim, shape is [D], so data is [B, T, D]
                data_flat = data.reshape(-1, shape[0])  # [B*T, D]
                mean = data_flat.mean(dim=0)
                std = data_flat.std(dim=0) + 1e-6
                scale = 1.0 / std
                offset = -mean / std
                stats = {
                    'min': data_flat.min(dim=0)[0],
                    'max': data_flat.max(dim=0)[0],
                    'mean': mean,
                    'std': std
                }
            
            self.normalizer[key] = SingleFieldLinearNormalizer.create_manual(
                scale=scale, offset=offset, input_stats_dict=stats)
        
        # Normalize actions
        actions_flat = dummy_actions.reshape(-1, dummy_actions.shape[-1])
        action_mean = actions_flat.mean(dim=0)
        action_std = actions_flat.std(dim=0) + 1e-6
        action_scale = 1.0 / action_std
        action_offset = -action_mean / action_std
        action_stats = {
            'min': actions_flat.min(dim=0)[0],
            'max': actions_flat.max(dim=0)[0],
            'mean': action_mean,
            'std': action_std
        }
        
        self.normalizer['action'] = SingleFieldLinearNormalizer.create_manual(
            scale=action_scale, offset=action_offset, input_stats_dict=action_stats)
        
        print("Normalizer initialized with shape meta-based parameters")
        
    def _init_optimizer(self):
        """Initialize optimizer."""
        opt_config = self.config.optimizer
        self.optimizer = torch.optim.AdamW(
            list(self.obs_encoder.parameters()) + list(self.model.parameters()),
            lr=opt_config.lr,
            betas=opt_config.betas,
            eps=opt_config.eps,
            weight_decay=opt_config.weight_decay
        )
        
    def compute_loss(self, batch):
        """Compute the diffusion loss."""
        # Normalize observations and actions
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        
        batch_size = nactions.shape[0]
        action_horizon = nactions.shape[1]
        
        # Verify action horizon matches shape_meta
        assert action_horizon == self.action_horizon, f"Expected action horizon {self.action_horizon}, got {action_horizon}"
        
        # Get observation features
        obs_features = self.obs_encoder(nobs)  # [B, obs_feature_dim]
        
        # Global condition should be [B, global_cond_dim] - one per batch
        global_cond = obs_features  # [B, obs_feature_dim]
        
        # Keep actions in 3D format for the model: [B, T, action_dim]
        # Generate noise in the same format
        noise = torch.randn_like(nactions)  # [B, T, action_dim]
        
        # Generate timesteps for each batch
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, 
                                (batch_size,), device=self.device)
        
        # Add noise to actions
        noisy_actions = self.noise_scheduler.add_noise(nactions, noise, timesteps)
        
        # Predict noise - model expects [B, T, action_dim] format
        noise_pred = self.model(noisy_actions, timesteps, global_cond=global_cond)
        
        # Compute loss
        loss = nn.functional.mse_loss(noise_pred, noise)
        
        return loss
    
    def train(self, dataset, num_epochs=None, batch_size=None, save_path=None):
        """Train the diffusion model."""
        # Use config values if not provided
        num_epochs = num_epochs or self.config.training.num_epochs
        batch_size = batch_size or self.config.training.batch_size
        save_path = save_path or self.config.training.save_path
        
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        # Create EMA models
        ema_decay = 0.999
        obs_encoder_ema = copy.deepcopy(self.obs_encoder)
        model_ema = copy.deepcopy(self.model)
        
        for p in obs_encoder_ema.parameters():
            p.requires_grad = False
        for p in model_ema.parameters():
            p.requires_grad = False
            
        losses = []
        epochs = []
        
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            total_loss = 0
            num_batches = 0
            
            for batch in dataloader:
                # Move to device
                batch = dict_apply(batch, lambda x: x.to(self.device))
                
                # Compute loss
                loss = self.compute_loss(batch)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                # Update EMA models
                with torch.no_grad():
                    for ema_param, param in zip(obs_encoder_ema.parameters(), self.obs_encoder.parameters()):
                        ema_param.data.mul_(ema_decay).add_(param.data, alpha=1 - ema_decay)
                    for ema_param, param in zip(model_ema.parameters(), self.model.parameters()):
                        ema_param.data.mul_(ema_decay).add_(param.data, alpha=1 - ema_decay)
            
            avg_loss = total_loss / num_batches
            losses.append(avg_loss)
            epochs.append(epoch)
            
            # Print every 10 epochs
            if epoch % 10 == 0:
                print(f"Epoch {epoch:03d}  Loss: {avg_loss:.4f}")
                
            # Early stopping
            if avg_loss < 0.001:
                print(f"Early stopping at epoch {epoch:03d} as loss < 0.001")
                break
        
        # Save EMA models
        torch.save({
            "obs_encoder": obs_encoder_ema.state_dict(),
            "model": model_ema.state_dict(),
            "normalizer": self.normalizer.state_dict(),
            "shape_meta": self.shape_meta
        }, save_path)
        print(f"✓ Saved {save_path} (EMA weights)")
        
        # Plot loss curve
        plt.figure()
        plt.plot(epochs, losses, label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss over Epochs')
        plt.legend()
        plt.savefig('loss_curve.png')
        plt.close()
        print("Saved loss curve to loss_curve.png")
        
        return losses

def create_dataset_adapter(original_dataset):
    """Convert your OneSampleDataset to the format expected by diffusion_policy."""
    class DatasetAdapter:
        def __init__(self, original_ds):
            self.original_ds = original_ds
            
        def __len__(self):
            return len(self.original_ds)
            
        def __getitem__(self, idx):
            # Get original data
            original_data = self.original_ds[idx]
            
            # If the original data is already in the correct format, return as is
            if 'obs' in original_data and 'action' in original_data:
                return original_data
            
            # Otherwise, convert from old format
            # Assuming your original data has: image, low, action
            # We'll create a binary mask from the image (you can modify this)
            image = original_data['image']
            
            # Create a simple binary mask (you can replace this with your actual mask)
            # For now, we'll create a mask based on image intensity
            if image.dim() == 3:  # [C, H, W]
                mask = (image.mean(dim=0) > 0.5).float().unsqueeze(0)  # [1, H, W]
            else:
                mask = torch.randint(0, 2, (1, 224, 224)).float()
            
            return {
                'obs': {
                    'image': image,  # RGB image
                    'mask': mask,    # Binary mask
                    'low': original_data['low']  # Low-dimensional data
                },
                'action': original_data['action']  # Action
            }
    
    return DatasetAdapter(original_dataset)

def main():
    """Main training function."""
    print("============================================================")
    print("Training Diffusion Policy with diffusion_policy Framework")
    print("============================================================")
    
    # Initialize trainer with config
    trainer = SimpleDiffusionTrainer()
    print(f"Using device: {trainer.device}")
    
    # Option 1: Use dummy dataset for testing
    class DummyDataset:
        def __init__(self, num_samples=1000, shape_meta=None):
            self.num_samples = num_samples
            self.shape_meta = shape_meta
            
        def __len__(self):
            return self.num_samples
            
        def __getitem__(self, idx):
            # Create dummy data matching shape_meta
            obs_data = {}
            
            for key, attr in self.shape_meta['obs'].items():
                shape = tuple(attr['shape'])
                horizon = attr.get('horizon', 1)
                obs_type = attr.get('type', 'low_dim')
                
                if obs_type == 'rgb':
                    obs_data[key] = torch.rand(horizon, *shape)  # [T, C, H, W]
                elif obs_type == 'mask':
                    obs_data[key] = torch.randint(0, 2, (horizon, *shape)).float()  # [T, C, H, W]
                elif obs_type == 'low_dim':
                    obs_data[key] = torch.randn(horizon, *shape)  # [T, D]
            
            # Create action data
            action_shape = self.shape_meta['action']['shape']
            action_horizon = self.shape_meta['action'].get('horizon', 16)
            action_data = torch.randn(action_horizon, *action_shape)  # [T, D]
            
            return {
                'obs': obs_data,
                'action': action_data
            }
    
    # Option 2: Use your actual OneSampleDataset (uncomment and modify as needed)
    # from your_dataset_file import OneSampleDataset
    # original_dataset = OneSampleDataset()
    # dataset = create_dataset_adapter(original_dataset)
    
    # For now, use dummy dataset
    original_dataset = DummyDataset(num_samples=1, shape_meta=trainer.shape_meta)
    dataset = create_dataset_adapter(original_dataset)
    
    # Train
    losses = trainer.train(dataset, batch_size=1)
    
    print("Training completed!")

if __name__ == "__main__":
    main() 