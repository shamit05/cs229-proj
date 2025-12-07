import torch
import torch.nn as nn
import numpy as np

def debug_diffusion_training():
    """Debug the diffusion training process step by step."""
    
    # Create constant dummy data (same as your dataset)
    constant_eef_pos = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    constant_eef_rot = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
    constant_gripper = np.array([0.5], dtype=np.float32)
    constant_action = np.array([0.1] * 20, dtype=np.float32)
    
    # Convert to tensors
    obs_flat = torch.from_numpy(np.concatenate([constant_eef_pos, constant_eef_rot, constant_gripper])).unsqueeze(0).float()
    action_target = torch.from_numpy(constant_action).unsqueeze(0).float()
    
    print("=== Dataset Debug ===")
    print(f"Action shape: {action_target.shape}")
    print(f"Action mean: {action_target.mean():.6f}, std: {action_target.std():.6f}")
    print(f"Action values: {action_target[0, :5]}...")  # First 5 values
    
    # Create a simple model for testing
    class SimpleModel(nn.Module):
        def __init__(self, obs_dim, action_dim):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(obs_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU()
            )
            self.action_head = nn.Linear(64, action_dim)
            
        def forward(self, obs, timestep=None):
            # Simple forward pass
            encoded = self.encoder(obs)
            return self.action_head(encoded)
    
    print(f"\n=== Data Shapes ===")
    print(f"Obs shape: {obs_flat.shape}")
    print(f"Action target shape: {action_target.shape}")
    
    # Create model
    model = SimpleModel(obs_flat.shape[1], action_target.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    print(f"\n=== Model Info ===")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Test forward pass
    with torch.no_grad():
        pred = model(obs_flat)
        print(f"Prediction shape: {pred.shape}")
        print(f"Prediction mean: {pred.mean():.6f}, std: {pred.std():.6f}")
    
    # Test training for a few steps
    print(f"\n=== Training Debug ===")
    for step in range(10):
        optimizer.zero_grad()
        
        # Forward pass
        pred = model(obs_flat)
        
        # Simple MSE loss (no diffusion noise for debugging)
        loss = nn.MSELoss()(pred, action_target)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        grad_norm = 0
        for param in model.parameters():
            if param.grad is not None:
                grad_norm += param.grad.norm().item() ** 2
        grad_norm = grad_norm ** 0.5
        
        optimizer.step()
        
        print(f"Step {step:2d}: Loss={loss.item():.6f}, GradNorm={grad_norm:.6f}")
        
        if step == 0:
            print(f"  Initial pred: {pred[0, :5]}")
            print(f"  Target:       {action_target[0, :5]}")
        elif step == 9:
            print(f"  Final pred:   {pred[0, :5]}")
            print(f"  Target:       {action_target[0, :5]}")

if __name__ == "__main__":
    debug_diffusion_training() 