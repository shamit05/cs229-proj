import torch
import numpy as np
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer

class DummyMaskDataset(BaseImageDataset):
    def __init__(self, 
                 num_episodes=50, 
                 episode_length=100,
                 image_size=(224, 224),
                 action_dim=20,
                 obs_horizon=2,
                 action_horizon=16):
        """
        Creates dummy data with RGB images, binary masks, and actions.
        
        Args:
            num_episodes: Number of episodes to generate
            episode_length: Length of each episode
            image_size: Size of RGB images and masks (H, W)
            action_dim: Dimension of action space
            obs_horizon: Number of observation timesteps
            action_horizon: Number of action timesteps
        """
        super().__init__()  # Call parent constructor
        self.num_episodes = num_episodes
        self.episode_length = episode_length
        self.image_size = image_size
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        
        # Generate dummy data
        self._generate_data()
        
        # Create normalizer
        self.normalizer = self._create_normalizer()
    
    def _generate_data(self):
        """Generate synthetic RGB images, masks, and actions."""
        H, W = self.image_size
        
        # Generate constant RGB images (all zeros)
        self.rgb_data = []
        for ep in range(self.num_episodes):
            episode_rgb = []
            # Create constant zero image
            constant_rgb = np.zeros((3, H, W), dtype=np.float32)
            
            for t in range(self.episode_length):
                episode_rgb.append(constant_rgb)
            self.rgb_data.append(np.array(episode_rgb))
        
        # Generate constant binary masks (all zeros)
        self.mask_data = []
        H, W = self.image_size
        
        # Create constant zero mask
        constant_mask = np.zeros((1, H, W), dtype=np.float32)
        
        for ep in range(self.num_episodes):
            episode_mask = []
            for t in range(self.episode_length):
                episode_mask.append(constant_mask)
            self.mask_data.append(np.array(episode_mask))
        
        # Generate constant low-dim proprioception data
        self.lowdim_data = []
        for ep in range(self.num_episodes):
            episode_lowdim = []
            # Create constant values
            constant_eef_pos = np.array([0.1, 0.2, 0.3], dtype=np.float32)
            constant_eef_rot = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
            constant_gripper = np.array([0.5], dtype=np.float32)
            constant_lowdim = np.concatenate([constant_eef_pos, constant_eef_rot, constant_gripper])
            
            for t in range(self.episode_length):
                episode_lowdim.append(constant_lowdim)
            self.lowdim_data.append(np.array(episode_lowdim))
        
        # Generate constant actions
        self.action_data = []
        for ep in range(self.num_episodes):
            episode_actions = []
            # Create constant action
            constant_action = np.array([0.1] * self.action_dim, dtype=np.float32)
            
            for t in range(self.episode_length):
                episode_actions.append(constant_action)
            self.action_data.append(np.array(episode_actions))
    
    def _create_normalizer(self):
        """Create a normalizer for the data."""
        normalizer = LinearNormalizer()
        
        # Compute stats for observations
        all_rgb = np.concatenate(self.rgb_data, axis=0)  # (N*T, 3, H, W)
        all_mask = np.concatenate(self.mask_data, axis=0)  # (N*T, 1, H, W)
        all_lowdim = np.concatenate(self.lowdim_data, axis=0)  # (N*T, D)
        all_actions = np.concatenate(self.action_data, axis=0)  # (N*T, A)
        
        # Normalize RGB (already in [0,1])
        rgb_scale = np.array([0.5, 0.5, 0.5])
        rgb_offset = np.array([0.5, 0.5, 0.5])
        rgb_stats = {
            'min': np.array([0.0, 0.0, 0.0]),
            'max': np.array([1.0, 1.0, 1.0]),
            'mean': np.array([0.5, 0.5, 0.5]),
            'std': np.array([0.5, 0.5, 0.5])
        }
        normalizer['camera0_rgb'] = SingleFieldLinearNormalizer.create_manual(
            scale=rgb_scale, offset=rgb_offset, input_stats_dict=rgb_stats)
        
        # Normalize mask (binary, keep as is)
        mask_scale = np.array([0.5])
        mask_offset = np.array([0.5])
        mask_stats = {
            'min': np.array([0.0]),
            'max': np.array([1.0]),
            'mean': np.array([0.5]),
            'std': np.array([0.5])
        }
        normalizer['camera0_mask'] = SingleFieldLinearNormalizer.create_manual(
            scale=mask_scale, offset=mask_offset, input_stats_dict=mask_stats)
        
        # Normalize low-dim
        eef_pos_mean = np.mean(all_lowdim[:, :3], axis=0)
        eef_pos_std = np.std(all_lowdim[:, :3], axis=0) + 1e-6
        eef_pos_scale = 1.0 / eef_pos_std
        eef_pos_offset = -eef_pos_mean / eef_pos_std
        eef_pos_stats = {
            'min': np.min(all_lowdim[:, :3], axis=0),
            'max': np.max(all_lowdim[:, :3], axis=0),
            'mean': eef_pos_mean,
            'std': eef_pos_std
        }
        normalizer['robot0_eef_pos'] = SingleFieldLinearNormalizer.create_manual(
            scale=eef_pos_scale, offset=eef_pos_offset, input_stats_dict=eef_pos_stats)
        
        eef_rot_mean = np.mean(all_lowdim[:, 3:9], axis=0)
        eef_rot_std = np.std(all_lowdim[:, 3:9], axis=0) + 1e-6
        eef_rot_scale = 1.0 / eef_rot_std
        eef_rot_offset = -eef_rot_mean / eef_rot_std
        eef_rot_stats = {
            'min': np.min(all_lowdim[:, 3:9], axis=0),
            'max': np.max(all_lowdim[:, 3:9], axis=0),
            'mean': eef_rot_mean,
            'std': eef_rot_std
        }
        normalizer['robot0_eef_rot_axis_angle'] = SingleFieldLinearNormalizer.create_manual(
            scale=eef_rot_scale, offset=eef_rot_offset, input_stats_dict=eef_rot_stats)
        
        gripper_mean = np.mean(all_lowdim[:, 9:], axis=0)
        gripper_std = np.std(all_lowdim[:, 9:], axis=0) + 1e-6
        gripper_scale = 1.0 / gripper_std
        gripper_offset = -gripper_mean / gripper_std
        gripper_stats = {
            'min': np.min(all_lowdim[:, 9:], axis=0),
            'max': np.max(all_lowdim[:, 9:], axis=0),
            'mean': gripper_mean,
            'std': gripper_std
        }
        normalizer['robot0_gripper_width'] = SingleFieldLinearNormalizer.create_manual(
            scale=gripper_scale, offset=gripper_offset, input_stats_dict=gripper_stats)
        
        # Normalize actions
        action_mean = np.mean(all_actions, axis=0)
        action_std = np.std(all_actions, axis=0) + 1e-6
        action_scale = 1.0 / action_std
        action_offset = -action_mean / action_std
        action_stats = {
            'min': np.min(all_actions, axis=0),
            'max': np.max(all_actions, axis=0),
            'mean': action_mean,
            'std': action_std
        }
        normalizer['action'] = SingleFieldLinearNormalizer.create_manual(
            scale=action_scale, offset=action_offset, input_stats_dict=action_stats)
        
        return normalizer
    
    def __len__(self):
        return self.num_episodes * self.episode_length
    
    def __getitem__(self, idx):
        # Use deterministic indexing instead of random sampling
        episode_idx = idx // self.episode_length
        start_t = idx % self.episode_length
        
        # Handle case where episode_length=1 but obs_horizon>1
        if self.episode_length == 1 and self.obs_horizon > 1:
            # Repeat the single timestep to create the required horizon
            rgb = np.repeat(self.rgb_data[episode_idx][start_t:start_t+1], self.obs_horizon, axis=0).astype(np.float32)
            mask = np.repeat(self.mask_data[episode_idx][start_t:start_t+1], self.obs_horizon, axis=0).astype(np.float32)
            lowdim = np.repeat(self.lowdim_data[episode_idx][start_t:start_t+1], self.obs_horizon, axis=0).astype(np.float32)
            action = np.repeat(self.action_data[episode_idx][start_t:start_t+1], self.obs_horizon, axis=0).astype(np.float32)
        else:
            # Ensure we have enough frames for obs_horizon
            if start_t + self.obs_horizon > self.episode_length:
                start_t = self.episode_length - self.obs_horizon
            
            end_t = start_t + self.obs_horizon

            rgb = self.rgb_data[episode_idx][start_t:end_t].astype(np.float32)         # [T, 3, H, W]
            mask = self.mask_data[episode_idx][start_t:end_t].astype(np.float32)       # [T, 1, H, W]
            lowdim = self.lowdim_data[episode_idx][start_t:end_t].astype(np.float32)   # [T, D]
            action = self.action_data[episode_idx][start_t:end_t].astype(np.float32)   # [T, A]

        # Split lowdim into components
        eef_pos = lowdim[:, :3]
        eef_rot = lowdim[:, 3:9]
        gripper = lowdim[:, 9:]

        obs = {
            "camera0_rgb": torch.from_numpy(rgb),           # [T, 3, H, W]
            "camera0_mask": torch.from_numpy(mask),         # [T, 1, H, W]
            "robot0_eef_pos": torch.from_numpy(eef_pos),    # [T, 3]
            "robot0_eef_rot_axis_angle": torch.from_numpy(eef_rot),  # [T, 6]
            "robot0_gripper_width": torch.from_numpy(gripper),       # [T, 1]
        }
        action = torch.from_numpy(action)                   # [T, A]
        obs = {k: v.float() for k, v in obs.items()}
        action = action.float()
        
        # Debug print (only for first few calls)
        if idx < 3:
            print(f"DEBUG: Sample {idx}")
            print(f"  RGB shape: {rgb.shape}, RGB mean: {rgb.mean():.6f}, RGB std: {rgb.std():.6f}")
            print(f"  Mask shape: {mask.shape}, Mask mean: {mask.mean():.6f}")
            print(f"  Action shape: {action.shape}, Action mean: {action.mean():.6f}, Action std: {action.std():.6f}")
            print(f"  EEF pos: {eef_pos[0]}")
            print(f"  EEF rot: {eef_rot[0]}")
            print(f"  Gripper: {gripper[0]}")
        
        return {"obs": obs, "action": action}
    
    def get_normalizer(self):
        return self.normalizer
    
    def get_all_actions(self) -> torch.Tensor:
        """Return all actions as a tensor."""
        all_actions = []
        for episode_actions in self.action_data:
            all_actions.append(episode_actions)
        return torch.from_numpy(np.concatenate(all_actions, axis=0)).float()
    
    def get_validation_dataset(self):
        """Create a validation dataset with just one example."""
        val_dataset = DummyMaskDataset(
            num_episodes=1,
            episode_length=1,
            image_size=self.image_size,
            action_dim=self.action_dim,
            obs_horizon=self.obs_horizon,
            action_horizon=self.action_horizon
        )
        return val_dataset 