import matplotlib.pyplot as plt
import re
import os
import glob

# Automatically find the most recent logs.json.txt file
search_root = 'deps/universal_manipulation_interface/data/outputs'
log_files = glob.glob(os.path.join(search_root, '**', 'logs.json.txt'), recursive=True)
if not log_files:
    raise FileNotFoundError(f'No logs.json.txt files found under {search_root}')
log_path = max(log_files, key=os.path.getmtime)
print(f"Using log file: {log_path}")

steps = []
losses = []

# Regex to extract step/epoch and loss value
loss_pattern = re.compile(r"(step|epoch)[ =:]+(\\d+)[^\n]*loss[ =:]+([0-9.eE+-]+)")
alt_loss_pattern = re.compile(r"loss[ =:]+([0-9.eE+-]+)")

with open(log_path, 'r') as f:
    for i, line in enumerate(f):
        match = loss_pattern.search(line)
        if match:
            step = int(match.group(2))
            loss = float(match.group(3))
            steps.append(step)
            losses.append(loss)
        else:
            # fallback: just look for 'loss:'
            match = alt_loss_pattern.search(line)
            if match:
                steps.append(i)
                losses.append(float(match.group(1)))

if not losses:
    raise ValueError('No loss values found in log file.')

plt.figure(figsize=(8, 5))
plt.plot(steps, losses, marker='o', linestyle='-', label='Training Loss')
plt.xlabel('Step/Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show() 