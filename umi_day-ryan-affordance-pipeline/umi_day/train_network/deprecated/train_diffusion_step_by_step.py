#!/usr/bin/env python3
"""
Tiny diffusion-policy trainer (ε-prediction loss).
Starting point for building up to the full diffusion_policy framework.

This version uses shape meta for flexibility like other training files.
"""
import math, torch, torch.nn as nn
from torch.utils.data import DataLoader
import copy
import matplotlib.pyplot as plt
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import sys
import pathlib
import numpy as np
from omegaconf import OmegaConf

# Add the project root to the path
ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
sys.path.append(ROOT_DIR)

from umi_day.common import import_umi_source
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.ema_model import EMAModel
from einops import reduce


class StepByStepDiffusionTrainer:
    def __init__(self, config_path="config/task/step_by_step_simple.yaml", device=None):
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
        """Initialize the observation encoder using shape meta."""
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
            mask_output_dim=encoder_config.mask_output_dim,
            concat_rgb_mask_channels=encoder_config.get('concat_rgb_mask_channels', False)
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
        
        # Create normalizer
        self.normalizer = LinearNormalizer()
        
        # Initialize normalizer with dummy data to set up the parameters
        self._init_normalizer()
        
        print(f"Vision params: {sum(p.numel() for p in self.obs_encoder.parameters()):,}")
        print(f"Diffusion params: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def _init_normalizer(self):
        """Initialize the normalizer with proper parameters based on shape_meta."""
        # Create dummy data to compute normalization stats
        batch_size = 100
        
        # Create flat dictionary for normalizer (not nested)
        dummy_data = {}
        
        # Add observations to flat dict
        for key in self.obs_keys:
            shape = self.obs_shape_map[key]
            horizon = self.obs_horizon_map[key]
            obs_type = self.obs_type_map[key]
            
            if obs_type == 'rgb':
                # RGB images: normalize to [0, 1] range
                dummy_data[key] = torch.rand(batch_size, horizon, *shape, device=self.device)
            elif obs_type == 'mask':
                # Binary masks: keep as is
                dummy_data[key] = torch.randint(0, 2, (batch_size, horizon, *shape), device=self.device).float()
            elif obs_type == 'low_dim':
                # Low-dim data: random normal
                dummy_data[key] = torch.randn(batch_size, horizon, *shape, device=self.device)
        
        # Add actions to flat dict
        dummy_data['action'] = torch.randn(batch_size, self.action_horizon, self.action_dim, device=self.device)
        
        # Fit normalizer
        self.normalizer.fit(dummy_data, mode='limits', last_n_dims=1)
        
    def _init_optimizer(self):
        """Initialize optimizer with separate parameter groups for RGB and mask."""
        opt_config = self.config.optimizer
        
        # Get separate parameter groups from the observation encoder
        rgb_params = self.obs_encoder.get_rgb_params()
        mask_params = self.obs_encoder.get_mask_params()
        diffusion_params = list(self.model.parameters())
        
        # Create parameter groups with different learning rates
        param_groups = [
            # Diffusion model parameters (base learning rate)
            {
                'params': diffusion_params,
                'lr': opt_config.lr,
                'betas': opt_config.betas,
                'eps': opt_config.eps,
                'weight_decay': opt_config.weight_decay
            },
            # RGB encoder parameters
            {
                'params': rgb_params,
                'lr': opt_config.rgb_lr,
                'betas': opt_config.betas,
                'eps': opt_config.eps,
                'weight_decay': opt_config.weight_decay
            },
            # Mask encoder parameters (typically lower learning rate)
            {
                'params': mask_params,
                'lr': opt_config.mask_lr,
                'betas': opt_config.betas,
                'eps': opt_config.eps,
                'weight_decay': opt_config.weight_decay
            }
        ]
        
        self.optimizer = torch.optim.AdamW(param_groups)
        
        # Print parameter group information
        print(f"Parameter groups:")
        print(f"  Diffusion model: {sum(p.numel() for p in diffusion_params):,} params, lr={opt_config.lr}")
        print(f"  RGB encoder: {sum(p.numel() for p in rgb_params):,} params, lr={opt_config.rgb_lr}")
        print(f"  Mask encoder: {sum(p.numel() for p in mask_params):,} params, lr={opt_config.mask_lr}")
        
        # Initialize EMA
        ema_config = self.config.ema
        self.ema_model = EMAModel(
            copy.deepcopy(self.model),
            update_after_step=ema_config.update_after_step,
            inv_gamma=ema_config.inv_gamma,
            power=ema_config.power,
            min_value=ema_config.min_value,
            max_value=ema_config.max_value
        )
        
    def create_dummy_dataset(self, num_samples=1):
        """Create dummy dataset matching shape meta."""
        class DummyDataset:
            def __init__(self, num_samples, shape_meta, device):
                self.num_samples = num_samples
                self.shape_meta = shape_meta
                self.device = device
                self.obs_keys = list(shape_meta['obs'].keys())
                self.obs_shape_map = {k: tuple(v['shape']) for k, v in shape_meta['obs'].items()}
                self.obs_type_map = {k: v.get('type', 'low_dim') for k, v in shape_meta['obs'].items()}
                self.obs_horizon_map = {k: v.get('horizon', 1) for k, v in shape_meta['obs'].items()}
                self.action_shape = tuple(shape_meta['action']['shape'])
                self.action_horizon = shape_meta['action'].get('horizon', 16)
                
                self.samples = [self.generate_sample(i) for i in range(num_samples)]
                
            def __len__(self):
                return self.num_samples
            
            def __getitem__(self, idx):
                return self.samples[idx]
                
            def generate_sample(self, idx):
                generator = torch.Generator()
                generator.manual_seed(idx)
                
                # Create flat data structure (not nested)
                sample = {}
                
                # Add observations to flat dict
                for key in self.obs_keys:
                    shape = self.obs_shape_map[key]
                    horizon = self.obs_horizon_map[key]
                    obs_type = self.obs_type_map[key]
                    
                    if obs_type == 'rgb':
                        sample[key] = torch.rand(horizon, *shape, generator=generator)
                    elif obs_type == 'mask':
                        sample[key] = torch.randint(0, 2, (horizon, *shape), generator=generator).float()
                    elif obs_type == 'low_dim':
                        sample[key] = torch.randn(horizon, *shape, generator=generator)
                
                # Add action data to flat dict
                sample['action'] = (torch.rand(self.action_horizon, *self.action_shape, generator=generator) - 0.5) * 2
                
                return sample
        
        return DummyDataset(num_samples, self.shape_meta, self.device)
    
    def compute_loss(self, batch):
        """Compute diffusion loss using shape meta with built-in EMA."""
        # Extract data from batch (batch is already flat from dataloader)
        actions = batch['action']  # (B, T, action_dim)
        
        B = actions.size(0)
        
        # 1. Normalize actions before diffusion
        normalized_actions = self.normalizer['action'].normalize(actions)
        
        # 2. Create trajectory (for framework compatibility)
        trajectory = normalized_actions  # (B, horizon, act_dim)
        
        # 3. Generate condition mask (all False for no inpainting)
        condition_mask = torch.zeros_like(trajectory, dtype=torch.bool)
        
        # 4. Sample noise and timesteps
        noise = torch.randn_like(trajectory)
        # Input perturbation: add additional noise to alleviate exposure bias
        input_perturb = self.config.training.input_perturb
        noise_new = noise + input_perturb * torch.randn_like(trajectory)
        timesteps = torch.randint(0, self.config.training.diffusion_process_length, (B,), device=self.device)
        
        # 5. Add noise to trajectory (using perturbed noise)
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise_new, timesteps)
        
        # 6. Compute loss mask (inverse of condition mask)
        loss_mask = ~condition_mask
        
        # 7. Apply conditioning (no effect since condition_mask is all False)
        noisy_trajectory[condition_mask] = trajectory[condition_mask]
        
        # 8. Prepare context from observations (batch is flat, so extract obs keys)
        obs_data = {key: batch[key] for key in self.obs_keys if key in batch}
        global_cond = self._encode_observations(obs_data)
        
        # 9. Predict noise with main model
        pred = self.model(noisy_trajectory, timesteps, global_cond=global_cond)
        
        # 10. Estimate action using EMA model (built-in EMA)
        estimated_action = self._estimate_action_with_ema(noisy_trajectory, timesteps, global_cond)
        
        # 11. Framework-style loss computation
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise  # Use original noise (not perturbed) as target
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")
        
        # 12. Main diffusion loss
        main_loss = nn.functional.mse_loss(pred, target, reduction='none')
        main_loss = main_loss * loss_mask.type(main_loss.dtype)
        main_loss = reduce(main_loss, 'b ... -> b (...)', 'mean')
        main_loss = main_loss.mean()
        
        # 13. EMA loss (additional supervision from EMA-estimated actions)
        ema_loss = self._compute_ema_loss(estimated_action, trajectory, timesteps, current_epoch=0)  # Will be updated in training loop
        
        # 14. Combined loss
        total_loss = main_loss + ema_loss
        
        return total_loss
    
    def _compute_loss_with_epoch(self, batch, current_epoch):
        """Compute diffusion loss with epoch information for EMA warmup."""
        # Extract data from batch (batch is already flat from dataloader)
        actions = batch['action']  # (B, T, action_dim)
        
        B = actions.size(0)
        
        # 1. Normalize actions before diffusion
        normalized_actions = self.normalizer['action'].normalize(actions)
        
        # 2. Create trajectory (for framework compatibility)
        trajectory = normalized_actions  # (B, horizon, act_dim)
        
        # 3. Generate condition mask (all False for no inpainting)
        condition_mask = torch.zeros_like(trajectory, dtype=torch.bool)
        
        # 4. Sample noise and timesteps
        noise = torch.randn_like(trajectory)
        # Input perturbation: add additional noise to alleviate exposure bias
        input_perturb = self.config.training.input_perturb
        noise_new = noise + input_perturb * torch.randn_like(trajectory)
        timesteps = torch.randint(0, self.config.training.diffusion_process_length, (B,), device=self.device)
        
        # 5. Add noise to trajectory (using perturbed noise)
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise_new, timesteps)
        
        # 6. Compute loss mask (inverse of condition mask)
        loss_mask = ~condition_mask
        
        # 7. Apply conditioning (no effect since condition_mask is all False)
        noisy_trajectory[condition_mask] = trajectory[condition_mask]
        
        # 8. Prepare context from observations (batch is flat, so extract obs keys)
        obs_data = {key: batch[key] for key in self.obs_keys if key in batch}
        global_cond = self._encode_observations(obs_data)
        
        # 9. Predict noise with main model
        pred = self.model(noisy_trajectory, timesteps, global_cond=global_cond)
        
        # 10. Estimate action using EMA model (built-in EMA)
        estimated_action = self._estimate_action_with_ema(noisy_trajectory, timesteps, global_cond)
        
        # 11. Framework-style loss computation
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise  # Use original noise (not perturbed) as target
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")
        
        # 12. Main diffusion loss
        main_loss = nn.functional.mse_loss(pred, target, reduction='none')
        main_loss = main_loss * loss_mask.type(main_loss.dtype)
        main_loss = reduce(main_loss, 'b ... -> b (...)', 'mean')
        main_loss = main_loss.mean()
        
        # 13. EMA loss (additional supervision from EMA-estimated actions)
        ema_loss = self._compute_ema_loss(estimated_action, trajectory, timesteps, current_epoch)
        
        # 14. Combined loss
        total_loss = main_loss + ema_loss
        
        return total_loss
    
    def _encode_observations(self, obs_data):
        """Encode observations using the observation encoder."""
        # Create observation dict in the format expected by TimmObsEncoder
        obs_dict = {}
        for key in self.obs_keys:
            if key in obs_data:
                obs_dict[key] = obs_data[key]
        
        # Encode observations
        encoded = self.obs_encoder(obs_dict)
        return encoded
    
    def _estimate_action_with_ema(self, noisy_trajectory, timesteps, global_cond):
        """Estimate action using EMA model during forward diffusion."""
        if not self.config.training.use_builtin_ema:
            return None
        
        with torch.no_grad():
            # Use EMA model to predict the denoised action
            ema_pred = self.ema_model.averaged_model(noisy_trajectory, timesteps, global_cond=global_cond)
            
            # Convert noise prediction to sample prediction
            pred_type = self.noise_scheduler.config.prediction_type
            if pred_type == 'epsilon':
                # Convert epsilon prediction to sample prediction
                alpha_prod_t = self.noise_scheduler.alphas_cumprod[timesteps]
                alpha_prod_t = alpha_prod_t.view(-1, 1, 1)  # (B, 1, 1)
                
                # x_0 = (x_t - sqrt(1 - alpha_t) * epsilon) / sqrt(alpha_t)
                estimated_action = (noisy_trajectory - torch.sqrt(1 - alpha_prod_t) * ema_pred) / torch.sqrt(alpha_prod_t)
            elif pred_type == 'sample':
                estimated_action = ema_pred
            else:
                raise ValueError(f"Unsupported prediction type {pred_type}")
            
            return estimated_action
    
    def _compute_ema_loss(self, estimated_action, target_action, timesteps, current_epoch=0):
        """Compute additional loss using EMA-estimated actions."""
        if estimated_action is None:
            return 0.0
        
        # Weight the EMA loss based on timestep (more weight for later timesteps)
        # Later timesteps are closer to the final action, so EMA estimation is more reliable
        timestep_weights = timesteps.float() / self.config.training.diffusion_process_length
        timestep_weights = timestep_weights.view(-1, 1, 1)  # (B, 1, 1)
        
        # Compute MSE between estimated and target actions
        ema_loss = nn.functional.mse_loss(estimated_action, target_action, reduction='none')
        ema_loss = ema_loss * timestep_weights
        ema_loss = reduce(ema_loss, 'b ... -> b (...)', 'mean')
        ema_loss = ema_loss.mean()
        
        # Warmup the EMA loss scale over the first 1000 epochs
        warmup_epochs = 1000
        if current_epoch < warmup_epochs:
            ema_loss_scale = 0.001 * (current_epoch / warmup_epochs)  # Gradually increase from 0 to 0.001
        else:
            ema_loss_scale = 0.001  # Final scale after warmup
        
        return ema_loss * ema_loss_scale
    
    def train(self, dataset, num_epochs=None, batch_size=None, save_path=None):
        """Main training loop using efficient single-sample approach."""
        # Use config values or provided values
        num_epochs = num_epochs or self.config.training.num_epochs
        batch_size = batch_size or self.config.training.batch_size
        save_path = save_path or self.config.training.save_path
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epochs
        )
        
        losses = []
        epochs = []
        
        print(f"Starting training for {num_epochs} epochs with batch size {batch_size}")
        
        # Create a single sample and repeat it for training (efficient approach)
        sample = dataset[0]
        batch = {
            k: v[None,:].repeat(batch_size, *([1] * v.ndim)).to(self.device)
            for k, v in sample.items()
        }
        
        print(f"Created efficient batch with shape: {batch['action'].shape}")
        
        for epoch in range(num_epochs):
            # Compute loss on the same batch (no DataLoader overhead)
            # Pass current epoch for EMA loss warmup
            loss = self._compute_loss_with_epoch(batch, epoch)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update EMA
            with torch.no_grad():
                self.ema_model.step(self.model)
            
            # Step scheduler
            scheduler.step()
            
            # Log progress
            losses.append(loss.item())
            epochs.append(epoch)
            
            # Print loss only every 10 epochs
            if epoch % 10 == 0:
                current_lr = scheduler.get_last_lr()[0]
                if self.config.training.use_builtin_ema:
                    # Compute and log both main and EMA losses for debugging
                    with torch.no_grad():
                        # Recompute losses for logging using the epoch-aware method
                        actions = batch['action']
                        B = actions.size(0)
                        normalized_actions = self.normalizer['action'].normalize(actions)
                        trajectory = normalized_actions
                        noise = torch.randn_like(trajectory)
                        noise_new = noise + self.config.training.input_perturb * torch.randn_like(trajectory)
                        timesteps = torch.randint(0, self.config.training.diffusion_process_length, (B,), device=self.device)
                        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise_new, timesteps)
                        obs_data = {key: batch[key] for key in self.obs_keys if key in batch}
                        global_cond = self._encode_observations(obs_data)
                        
                        # Main loss
                        pred = self.model(noisy_trajectory, timesteps, global_cond=global_cond)
                        pred_type = self.noise_scheduler.config.prediction_type
                        if pred_type == 'epsilon':
                            target = noise
                        else:
                            target = trajectory
                        main_loss = nn.functional.mse_loss(pred, target)
                        
                        # EMA loss with epoch-aware scaling
                        estimated_action = self._estimate_action_with_ema(noisy_trajectory, timesteps, global_cond)
                        ema_loss = self._compute_ema_loss(estimated_action, trajectory, timesteps, epoch)
                        
                        print(f"epoch {epoch:03d}  Main: {main_loss.item():.4f}  EMA: {ema_loss.item():.4f}  Total: {loss.item():.4f}  lr {current_lr:.2e}")
                else:
                    print(f"epoch {epoch:03d}  ε-MSE {loss.item():.4f}  lr {current_lr:.2e}")
            
            # Early stopping if loss is below threshold
            if loss.item() < 0.001:
                print(f"Early stopping at epoch {epoch:03d} as loss < 0.001")
                break
        
        # Save model
        torch.save({
            "obs_encoder": self.obs_encoder.state_dict(),
            "model": self.ema_model.averaged_model.state_dict(),
            "normalizer": self.normalizer.state_dict(),
        }, save_path)
        print(f"✓ saved {save_path} (EMA weights)")
        
        # Plot loss curve
        self._plot_loss_curve(epochs, losses)
        

    
    def _plot_loss_curve(self, epochs, losses):
        """Plot and save loss curve."""
        plt.figure()
        plt.plot(epochs, losses, label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss over Epochs')
        plt.legend()
        plt.savefig('loss_curve.png')
        plt.close()
        print("Saved loss curve to loss_curve.png")


def main():
    """Main training function."""
    print("============================================================")
    print("Starting Step-by-Step Diffusion Training with Shape Meta")
    print("============================================================")
    
    # Initialize trainer with config
    trainer = StepByStepDiffusionTrainer()
    print(f"Using device: {trainer.device}")
    
    # Create dummy dataset
    dataset = trainer.create_dummy_dataset(num_samples=1)
    
    # Train
    trainer.train(dataset)


if __name__ == "__main__":
    main() 