import torch
import numpy as np
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer

class SingleDummyDataset(BaseImageDataset):
    def __init__(self, 
                 image_size=(224, 224),
                 action_dim=20,
                 obs_horizon=2,
                 action_horizon=16):
        """
        Creates a dataset that always returns the same single piece of data.
        This is perfect for testing if training works correctly.
        """
        super().__init__()
        self.image_size = image_size
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        
        # Generate a single piece of data
        self._generate_single_data()
        
        # Create normalizer
        self.normalizer = self._create_normalizer()
    
    def _generate_single_data(self):
        """Generate a single piece of data that will be repeated."""
        H, W = self.image_size
        
        # Simple RGB image - just a gradient
        rgb = np.zeros((self.obs_horizon, 3, H, W), dtype=np.float32)
        for t in range(self.obs_horizon):
            for c in range(3):
                rgb[t, c] = np.linspace(0, 1, H)[:, None] * np.linspace(0, 1, W)[None, :]
        self.rgb = rgb
        
        # Simple mask - just a circle in the center
        mask = np.zeros((self.obs_horizon, 1, H, W), dtype=np.float32)
        center_y, center_x = H // 2, W // 2
        radius = 30
        y_coords, x_coords = np.ogrid[:H, :W]
        circle_mask = ((x_coords - center_x)**2 + (y_coords - center_y)**2 <= radius**2).astype(np.float32)
        for t in range(self.obs_horizon):
            mask[t, 0] = circle_mask
        self.mask = mask
        
        # Simple low-dim data - just zeros
        self.lowdim = np.zeros((self.obs_horizon, 10), dtype=np.float32)  # 3+6+1 = 10
        
        # Simple action - just zeros
        self.action = np.zeros((self.action_horizon, self.action_dim), dtype=np.float32)
    
    def _create_normalizer(self):
        """Create a simple normalizer."""
        normalizer = LinearNormalizer()
        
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
        
        # Normalize low-dim components separately
        # robot0_eef_pos (3 dimensions)
        eef_pos_scale = np.array([1.0, 1.0, 1.0])
        eef_pos_offset = np.array([0.0, 0.0, 0.0])
        eef_pos_stats = {
            'min': np.array([0.0, 0.0, 0.0]),
            'max': np.array([0.0, 0.0, 0.0]),
            'mean': np.array([0.0, 0.0, 0.0]),
            'std': np.array([1.0, 1.0, 1.0])
        }
        normalizer['robot0_eef_pos'] = SingleFieldLinearNormalizer.create_manual(
            scale=eef_pos_scale, offset=eef_pos_offset, input_stats_dict=eef_pos_stats)
        
        # robot0_eef_rot_axis_angle (6 dimensions)
        eef_rot_scale = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        eef_rot_offset = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        eef_rot_stats = {
            'min': np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            'max': np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            'mean': np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            'std': np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        }
        normalizer['robot0_eef_rot_axis_angle'] = SingleFieldLinearNormalizer.create_manual(
            scale=eef_rot_scale, offset=eef_rot_offset, input_stats_dict=eef_rot_stats)
        
        # robot0_gripper_width (1 dimension)
        gripper_scale = np.array([1.0])
        gripper_offset = np.array([0.0])
        gripper_stats = {
            'min': np.array([0.0]),
            'max': np.array([0.0]),
            'mean': np.array([0.0]),
            'std': np.array([1.0])
        }
        normalizer['robot0_gripper_width'] = SingleFieldLinearNormalizer.create_manual(
            scale=gripper_scale, offset=gripper_offset, input_stats_dict=gripper_stats)
        
        # Normalize actions (all zeros)
        action_scale = np.array([1.0] * self.action_dim)
        action_offset = np.array([0.0] * self.action_dim)
        action_stats = {
            'min': np.array([0.0] * self.action_dim),
            'max': np.array([0.0] * self.action_dim),
            'mean': np.array([0.0] * self.action_dim),
            'std': np.array([1.0] * self.action_dim)
        }
        normalizer['action'] = SingleFieldLinearNormalizer.create_manual(
            scale=action_scale, offset=action_offset, input_stats_dict=action_stats)
        
        return normalizer
    
    def __len__(self):
        # Return a large number so we can train for many steps
        return 1000
    
    def __getitem__(self, idx):
        # Always return the same data regardless of idx
        rgb = self.rgb.copy()
        mask = self.mask.copy()
        lowdim = self.lowdim.copy()
        action = self.action.copy()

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
        return {"obs": obs, "action": action}
    
    def get_normalizer(self):
        return self.normalizer
    
    def get_all_actions(self) -> torch.Tensor:
        """Return all actions as a tensor."""
        return torch.from_numpy(self.action).float()
    
    def get_validation_dataset(self):
        """Return the same dataset for validation."""
        return SingleDummyDataset(
            image_size=self.image_size,
            action_dim=self.action_dim,
            obs_horizon=self.obs_horizon,
            action_horizon=self.action_horizon
        ) 