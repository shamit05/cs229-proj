"""
overlay_masks.py

Usage
-----
python overlay_masks.py \
    --zarr replay_buffer_my_session.zarr.zip \
    --out  overlay_debug.mp4 \
    --fps  30       # (optional, default 30) 
    --alpha 0.4     # mask opacity, default 0.4
"""

import argparse
import os
import cv2
import numpy as np
import zarr
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
from tqdm import tqdm

register_codecs()  # enable JPEG‑XL etc.

# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Overlay binary masks on RGB video")
parser.add_argument("--zarr", required=True, help=".zarr.zip dataset path")
parser.add_argument("--out", default=None, help="output .mp4 path (default: <zarr>_overlay.mp4)")
parser.add_argument("--fps", type=int, default=30, help="video FPS (default 30)")
parser.add_argument("--alpha", type=float, default=0.4, help="mask opacity 0‑1 (default 0.4)")
args = parser.parse_args()

zarr_path   = args.zarr
out_path    = args.out or os.path.splitext(zarr_path)[0] + "_overlay.mp4"
fps         = args.fps
alpha       = args.alpha

# ----------------------------------------------------------------------
# Load Zarr datasets
# ----------------------------------------------------------------------
root = zarr.open(zarr_path, mode="r")

rgb_ds   = root["data/camera0_main_rgb"]   # (N,H,W,3) uint8, RGB
mask_ds  = root["data/camera0_main_mask"]  # (N,H,W)   uint8 {0,1}

n_frames, H, W, _ = rgb_ds.shape
assert mask_ds.shape == (n_frames, H, W), "Mask shape mismatch"

print(f"[INFO] Frames: {n_frames}, resolution: {W}×{H}, FPS={fps}")
print(f"[INFO] Writing → {out_path}")

# ----------------------------------------------------------------------
# Video writer (OpenCV expects BGR)
# ----------------------------------------------------------------------
fourcc = cv2.VideoWriter_fourcc(*"mp4v")   # cross‑platform H.264
writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H), isColor=True)

# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------
for i in tqdm(range(n_frames), desc="Rendering"):
    frame_rgb  = rgb_ds[i]                 # RGB (H,W,3)
    mask       = mask_ds[i]                # (H,W)   0/1

    # --- build a red overlay where mask==1 ---
    overlay = np.zeros_like(frame_rgb)     # RGB
    overlay[..., 0] = 0                    # Blue
    overlay[..., 1] = 0                    # Green
    overlay[..., 2] = mask * 255           # Red

    # alpha‑blend: result = (1‑α)·frame + α·overlay
    out_rgb = cv2.addWeighted(frame_rgb, 1.0, overlay, alpha, 0)

    # OpenCV expects BGR order
    out_bgr = out_rgb[..., ::-1]
    writer.write(out_bgr)

writer.release()
print("[DONE] Video saved.")
