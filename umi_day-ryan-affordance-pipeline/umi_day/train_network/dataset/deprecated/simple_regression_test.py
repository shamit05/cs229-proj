import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Standalone dummy dataset generation (no external dependencies)
def create_constant_dummy_data():
    """Create constant dummy data for testing."""
    # Constant values
    constant_eef_pos = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    constant_eef_rot = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
    constant_gripper = np.array([0.5], dtype=np.float32)
    constant_action = np.array([0.1] * 20, dtype=np.float32)
    
    # Concatenate low-dim obs
    lowdim = np.concatenate([constant_eef_pos, constant_eef_rot, constant_gripper])
    
    return lowdim, constant_action

# Simple MLP for regression
class SimpleMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    def forward(self, x):
        return self.net(x)

def main():
    # Create constant dummy data
    x_data, y_data = create_constant_dummy_data()
    
    # Convert to tensors
    x = torch.from_numpy(x_data).unsqueeze(0).float()  # shape [1, D]
    y = torch.from_numpy(y_data).unsqueeze(0).float()  # shape [1, A]
    
    input_dim = x.shape[1]
    output_dim = y.shape[1]
    
    print(f"Input shape: {x.shape}, Output shape: {y.shape}")
    print(f"Input data: {x_data}")
    print(f"Target action: {y_data}")
    
    # Model
    model = SimpleMLP(input_dim, output_dim)
    optimizer = optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.MSELoss()
    
    # Train
    print("\nTraining...")
    for epoch in range(100):
        optimizer.zero_grad()
        y_pred = model(x)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0 or epoch < 10:
            print(f"Epoch {epoch:3d} Loss: {loss.item():.8f}")
        
        if loss.item() < 1e-6:
            print(f"Epoch {epoch:3d} Loss: {loss.item():.8f}")
            print("Loss is near zero, stopping early.")
            break
    
    # Final results
    with torch.no_grad():
        final_pred = model(x)
        final_loss = criterion(final_pred, y)
    
    print(f"\nFinal loss: {final_loss.item():.8f}")
    print(f"Target action:  {y.detach().cpu().numpy()[0]}")
    print(f"Predicted action: {final_pred.detach().cpu().numpy()[0]}")
    print(f"Difference: {np.abs(y.detach().cpu().numpy()[0] - final_pred.detach().cpu().numpy()[0])}")

if __name__ == "__main__":
    main() 