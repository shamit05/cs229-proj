# check_encoder_augmentation_overlay.py  ────────────────────────────────
import argparse, matplotlib.pyplot as plt, torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, DictConfig
from datetime import datetime
import cv2, numpy as np, os

from umi_day.train_network.dataset.umi_task_dataset import UmiTaskDataset
from umi_day.train_network.model.language.language_embedding import LanguageEmbedding
from umi_day.train_network.model.vision.timm_obs_encoder import TimmObsEncoder
from umi_day.train_network.common.augmentation import ImageAugmentation

# ---------------------------------------------------------------------
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("now",  lambda fmt: datetime.now().strftime(fmt))
parser = argparse.ArgumentParser()
parser.add_argument("--rb",        required=True, help="Replay-buffer .zarr.zip")
parser.add_argument("--cfg-root",  required=True,
                    help="Hydra *root* config directory (the one that contains umi_policy.yaml)")
parser.add_argument("--workspace-yaml", default="umi_policy.yaml",
                    help="Top-level yaml to compose (default: umi_policy.yaml)")
args = parser.parse_args()

# ---------------------------------------------------------------------
# 1) Compose the full Hydra hierarchy exactly like train.py does
# ---------------------------------------------------------------------
with initialize_config_dir(config_dir=args.cfg_root, version_base=None):
    cfg: DictConfig = compose(
        config_name=args.workspace_yaml,
        overrides=[f"task.dataset_path={args.rb}",],   # point to our replay-buffer
    )
OmegaConf.resolve(cfg)                               # all interpolations valid

# cf. hierarchy:
# cfg.task == multitask_umi_policy
# cfg.task.shape_meta   holds the final, fully-resolved shape_meta dictionary
shape_meta = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
shape_meta["obs"].pop("task_language", None)

# ---------------------------------------------------------------------
# 2) Build the dataset and get a batch from the DataLoader
# ---------------------------------------------------------------------
from torch.utils.data import DataLoader

BATCH_SIZE = 32

ds = UmiTaskDataset(
    shape_meta         = shape_meta,
    dataset_path       = args.rb,
    language_embedding = LanguageEmbedding("sentence-transformers/sentence-t5-base"),
    include_labels     = False,
    sample_type = "episode",
)
print("dataset length", len(ds))

dataloader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
batch = next(iter(dataloader))

# Print shapes for debugging
for k, v in batch['obs'].items():
    print(f"{k}: {v.shape}")

# ---------------------------------------------------------------------
# 3) Build the encoder and apply augmentation at encoder time
# ---------------------------------------------------------------------
import hydra
import omegaconf
print("[DEBUG] Augmentation config for encoder:")
print(omegaconf.OmegaConf.to_yaml(cfg.model.obs_encoder.train_image_augmentation))
encoder = hydra.utils.instantiate(cfg.model.obs_encoder)
encoder.train()  # ensure training mode for augmentation
# Explicitly call augmentation and use the result for visualization
aug_obs = encoder.train_image_augmentation.apply(batch['obs'])
print("[DEBUG] Augmented obs shape:", aug_obs["camera0_main_rgb"].shape)

# ---------------------------------------------------------------------
# 4) Overlay a frame of the augmented rgb and mask for visual inspection
# ---------------------------------------------------------------------
# Debug: save the first augmented RGB frame for direct comparison
import torchvision.utils as vutils
print("[DEBUG] Visualizing augmented obs (should be cropped):", aug_obs["camera0_main_rgb"].shape)
vutils.save_image(aug_obs["camera0_main_rgb"][0,0], "check_overlay_aug_rgb.png")
print("[DEBUG] Saved check_overlay_aug_rgb.png for first frame in batch.")
print("[DEBUG] Min/max: ", aug_obs["camera0_main_rgb"].min().item(), aug_obs["camera0_main_rgb"].max().item())
# Generate a single video with all frames from the batch sequentially
B = aug_obs["camera0_main_rgb"].shape[0]
T, _, H, W = aug_obs["camera0_main_rgb"][0].shape
OUT_MP4   = "overlay_encoder_aug.mp4"
FPS       = 30
ALPHA     = 0.35  # mask opacity (0-1)
vw = cv2.VideoWriter(
        OUT_MP4,
        cv2.VideoWriter_fourcc(*"avc1"),
        FPS, (W, H)
     )
print(f"Total frames: {B * T} (B={B}, T={T})")
for i in range(B):
    rgb_seq  = aug_obs["camera0_main_rgb"][i]   # (T,3,224,224) float32 [0,1]
    mask_seq = aug_obs["camera0_main_mask"][i]  # (T,1,224,224) float32 {0,1}
    for t in range(T):
        rgb  = (rgb_seq[t] * 255).byte().permute(1, 2, 0).numpy()       # → H,W,3  uint8
        m    = (mask_seq[t, 0] > 0).numpy()                             # → H,W    bool
        # ----- overlay green onto a copy of the frame -----
        frame = rgb.copy()
        frame[m] = (1.0 - ALPHA) * frame[m] + ALPHA * np.array([0, 255, 0])
        vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))   # RGB→BGR for OpenCV
print(f"saved → {os.path.abspath(OUT_MP4)}")
# Print tensor shapes and value ranges for verification for the first sample
print(f"✓ tensor shapes (sample 1):", aug_obs["camera0_main_rgb"][1].shape, aug_obs["camera0_main_mask"][1].shape)
print(f"✓ value ranges (sample 1):", aug_obs["camera0_main_rgb"][1].min().item(), aug_obs["camera0_main_rgb"][1].max().item(),
                              aug_obs["camera0_main_mask"][1].min().item(), aug_obs["camera0_main_mask"][1].max().item())
# ------------------------------------------------------------------ 