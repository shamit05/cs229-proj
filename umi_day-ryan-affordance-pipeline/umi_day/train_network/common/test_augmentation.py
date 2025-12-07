#!/usr/bin/env python3
# test_augmentation.py -----------------------------------------------------------
"""
Hydra-driven sanity-check for ImageAugmentation.
* Composes the full umi_policy config hierarchy.
* Builds ImageAugmentation with the config’s shape_meta & transforms.
* Runs on a single RGB + mask pair supplied by the user.
* Saves a 2×2 collage (orig RGB, aug RGB, orig overlay, aug overlay) to PNG.
"""

import argparse, cv2, torch, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, DictConfig
from datetime import datetime

# ------------------------------------------------------------------ CLI
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("now",  lambda fmt: datetime.now().strftime(fmt))
p = argparse.ArgumentParser()
p.add_argument("--rgb",  type=Path, required=False, help="input RGB image")
p.add_argument("--mask", type=Path, required=False, help="input mask image (grayscale)")
p.add_argument("--cfg-root",  type=Path, required=True, help="Hydra *root* (dir that contains umi_policy.yaml)")
p.add_argument("--workspace-yaml",  default="umi_policy.yaml", help="top-level YAML (default: umi_policy.yaml)")
p.add_argument("--out",  default="aug_overlay.png", help="output PNG")
p.add_argument("--batch-size", type=int, default=8, help="Batch size for test batch")
p.add_argument("--horizon", type=int, default=2, help="Horizon (T) for test batch")
args = p.parse_args()

# ------------------------------------------------------------------ helpers
def load_rgb(path: Path) -> torch.Tensor:      # (1,3,H,W) float32 0-1
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    t   = torch.from_numpy(img).float().permute(2,0,1) / 255.
    return t.unsqueeze(0)

def load_mask(path: Path) -> torch.Tensor:     # (1,1,H,W) float32 0/1
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    m = (m > 127).astype(np.float32)
    t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0)
    return t

def to_hw3(t: torch.Tensor) -> np.ndarray:     # (C,H,W) or (H,W) ➜ (H,W,3)
    if torch.is_tensor(t): t = t.cpu()
    if t.ndim == 3:          # C,H,W
        img = t.permute(1,2,0).numpy()
    else:                    # H,W
        img = t.numpy()[...,None]              # H,W,1
    if img.shape[2] == 1:
        img = np.repeat(img, 3, 2)
    return np.clip(img, 0, 1)

def overlay(red_mask: np.ndarray, rgb_img: np.ndarray, alpha=0.35) -> np.ndarray:
    """red_mask (H,W) 0/1,  rgb_img (H,W,3)"""
    y = rgb_img.copy()
    y[red_mask>0, 0] = (1-alpha)*y[red_mask>0,0] + alpha*1.0   # boost red
    y[red_mask>0, 1:] *= (1-alpha)                             # suppress G,B
    return y
# ------------------------------------------------------------------

# 1) compose hydra config -----------------------------------------------------
with initialize_config_dir(config_dir=str(args.cfg_root), version_base=None):
    cfg: DictConfig = compose(config_name=args.workspace_yaml)

OmegaConf.resolve(cfg)

# shape_meta & augmentation spec live under cfg.task
shape_meta   = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
aug_cfg      = cfg.task.train_image_transforms       # DictConfig with target + args
transforms   = aug_cfg.transforms                    # the list under train_image_transforms
obs_keys     = list(aug_cfg['keys'])  # keys we want to augment

# 2) build augmentor ---------------------------------------------------------
from umi_day.train_network.common.augmentation import ImageAugmentation
augmentor = ImageAugmentation(shape_meta=shape_meta,
                              transforms=transforms,
                              keys=obs_keys)

# 3) prepare a fake batch -----------------------------------------------------
B = args.batch_size
T = args.horizon
H, W = 224, 224

if args.rgb and args.mask:
    rgb = load_rgb(args.rgb).expand(B, T, -1, -1, -1)  # [B, T, 3, H, W]
    mask = load_mask(args.mask).expand(B, T, -1, -1, -1)  # [B, T, 1, H, W]
else:
    rgb = torch.rand(B, T, 3, H, W)
    mask = (torch.rand(B, T, 1, H, W) > 0.5).float()

batch = {
    "camera0_main_rgb": rgb,
    "camera0_main_mask": mask
}

# Save before augmentation for the first frame
import torchvision.utils as vutils
vutils.save_image(rgb[0,0], "before_aug.png")
print("[TestAug] Saved before_aug.png for first frame in batch.")

# 4) run augmentation ---------------------------------------------------------
aug = augmentor.apply(batch)
# Save after augmentation for the first frame
vutils.save_image(aug["camera0_main_rgb"][0,0], "after_aug.png")
print("[TestAug] Saved after_aug.png for first frame in batch.")

# Print shapes and value ranges for verification
print("✓ tensor shapes (before):", rgb.shape, mask.shape)
print("✓ tensor shapes (after):", aug["camera0_main_rgb"].shape, aug["camera0_main_mask"].shape)
print("✓ value ranges (before):", rgb.min().item(), rgb.max().item(), mask.min().item(), mask.max().item())
print("✓ value ranges (after):", aug["camera0_main_rgb"].min().item(), aug["camera0_main_rgb"].max().item(),
      aug["camera0_main_mask"].min().item(), aug["camera0_main_mask"].max().item())

# (Optional) Save a video of the first sample's sequence before and after augmentation
import cv2
OUT_MP4 = "test_aug_overlay.mp4"
FPS = 30
vw = cv2.VideoWriter(
    OUT_MP4,
    cv2.VideoWriter_fourcc(*"avc1"),
    FPS, (W, H)
)
ALPHA = 0.35
for t in range(T):
    rgb_frame = (rgb[0, t] * 255).byte().permute(1, 2, 0).numpy()
    mask_frame = (mask[0, t, 0] > 0).numpy()
    frame = rgb_frame.copy()
    frame[mask_frame] = (1.0 - ALPHA) * frame[mask_frame] + ALPHA * np.array([0, 255, 0])
    vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
for t in range(T):
    rgb_frame = (aug["camera0_main_rgb"][0, t] * 255).byte().permute(1, 2, 0).numpy()
    mask_frame = (aug["camera0_main_mask"][0, t, 0] > 0).numpy()
    frame = rgb_frame.copy()
    frame[mask_frame] = (1.0 - ALPHA) * frame[mask_frame] + ALPHA * np.array([0, 255, 0])
    vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
vw.release()
print(f"[TestAug] Saved overlay video of before/after augmentation to {OUT_MP4}")


# VERSION 2
# #!/usr/bin/env python3
# # test_augmentation.py ----------------------------------------------------------
# """
# Check that spatial transforms in ImageAugmentation move RGB & mask identically.

# usage:
#     python spatial_aug_test.py --rgb path/to/frame.png --mask path/to/mask.png
# """

# import argparse, cv2, numpy as np, torch, torchvision
# from pathlib import Path
# from omegaconf import OmegaConf
# import matplotlib.pyplot as plt

# # ──────────────────────────────────────────────────────────── CLI
# p = argparse.ArgumentParser()
# p.add_argument('--rgb',  type=Path, required=True, help='RGB image')
# p.add_argument('--mask', type=Path, required=True, help='matching binary mask')
# p.add_argument('--out',  default='orig_vs_aug.png', help='output PNG collage')
# p.add_argument('--crop-ratio', type=float, default=0.6,
#                help='RandomCrop ratio (default 0.6)')
# args = p.parse_args()

# # ─────────────────────────────────────────────────────── helpers
# def load_rgb(path: Path) -> torch.Tensor:
#     img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
#     return torch.from_numpy(img).float().permute(2, 0, 1) / 255.  # (3,H,W)

# def load_mask(path: Path) -> torch.Tensor:
#     m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
#     m = (m > 127).astype(np.float32)
#     return torch.from_numpy(m).unsqueeze(0)                       # (1,H,W)

# def to_numpy_hw3(t: torch.Tensor) -> np.ndarray:
#     """(C,H,W) → (H,W,3) RGB [0-1]"""
#     if t.shape[0] == 1:
#         img = t.squeeze(0).numpy()[..., None].repeat(3, axis=2)
#     else:
#         img = t.permute(1, 2, 0).numpy()
#     return np.clip(img, 0, 1)

# def overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha=0.35) -> np.ndarray:
#     red = np.zeros_like(rgb); red[..., 0] = 1
#     m3  = mask[..., None]
#     return (1 - alpha * m3) * rgb + alpha * m3 * red

# # ─────────────────────────────────────────────────────── 1) load data
# rgb  = load_rgb(args.rgb)                    # (3,H,W)
# mask = load_mask(args.mask)                  # (1,H,W)
# H, W = rgb.shape[-2:]
# assert mask.shape[-2:] == (H, W), "mask and RGB sizes differ"

# batch = {
#     "camera0_main_rgb":  rgb.unsqueeze(0),   # add batch dim  (1,3,H,W)
#     "camera0_main_mask": mask.unsqueeze(0)   # (1,1,H,W)
# }

# # ─────────────────────────────────────────────────────── 2) build augmentor
# from umi_day.train_network.common.augmentation import ImageAugmentation

# shape_meta = {
#     "obs": {
#         "camera0_main_rgb":  {"shape": [3, H, W], "type": "rgb"},
#         "camera0_main_mask": {"shape": [1, H, W], "type": "mask"},
#     }
# }

# transforms_cfg = [
#     OmegaConf.create({"type": "RandomCrop", "ratio": args.crop_ratio}),
# ]

# augmentor = ImageAugmentation(shape_meta, transforms_cfg,
#                               keys=["camera0_main_rgb", "camera0_main_mask"])

# # ─────────────────────────────────────────────────────── 3) apply
# aug = augmentor.apply(batch)
# aug_rgb  = aug["camera0_main_rgb"][0]        # (3,h,w)
# aug_mask = aug["camera0_main_mask"][0, 0]    # (h,w)

# # ─────────────────────────────────────────────────────── 4) visual collage
# orig_rgb_img  = to_numpy_hw3(rgb)
# orig_mask_img = mask.squeeze(0).numpy()
# aug_rgb_img   = to_numpy_hw3(aug_rgb)
# aug_mask_img  = aug_mask.numpy()

# fig, ax = plt.subplots(2, 2, figsize=(9, 9))
# for a in ax.ravel(): a.axis('off')
# ax[0, 0].set_title("orig RGB");        ax[0, 0].imshow(orig_rgb_img)
# ax[0, 1].set_title("aug  RGB");        ax[0, 1].imshow(aug_rgb_img)
# ax[1, 0].set_title("orig overlay");    ax[1, 0].imshow(
#     overlay_mask(orig_rgb_img, orig_mask_img))
# ax[1, 1].set_title("aug  overlay");    ax[1, 1].imshow(
#     overlay_mask(aug_rgb_img, aug_mask_img))

# plt.tight_layout(); plt.savefig(args.out, dpi=150); plt.close()
# print(f"✓ collage saved → {args.out}")

# # ─────────────────────────────────────────────────────── 5) numeric sanity
# nz_before = mask.sum().item()
# nz_after  = aug_mask.sum().item()
# print(f"non-zero mask pixels  before:{int(nz_before)}  after:{int(nz_after)}")
# print("✓ spatial crop changed mask size"
#       if nz_after < nz_before and nz_after > 0 else
#       "✗ mask seems unchanged – check logic")



# VERSON 1
# #!/usr/bin/env python3
# # test_augmentation.py  ───────────────────────────────────────────────
# """
# Quick visual & numeric sanity–check for ImageAugmentation.

# ▪ Loads an RGB image + matching mask (or makes synthetic ones).
# ▪ Applies RandomCrop (spatial) + ColorJitter (colour).
# ▪ Saves a 2×2 collage:
#       original RGB | augmented RGB
#       original mask| augmented mask
# ▪ Prints a few alignment statistics.
# """

# import argparse, cv2, numpy as np, torch, torchvision
# from omegaconf import OmegaConf
# import matplotlib.pyplot as plt
# from pathlib import Path

# # ──────────────────────────────────────────────────────────────────── argparse
# ap = argparse.ArgumentParser()
# ap.add_argument('--rgb',  type=Path, help='RGB image (H,W,3) in BGR/RGB/PNG/JPG')
# ap.add_argument('--mask', type=Path, help='binary mask (H,W or H,W,1/3)')
# ap.add_argument('--out',  default='augmentation_check.png', help='output PNG')
# args = ap.parse_args()

# # ───────────────────────────────────────────────────────  helpers & dummy data
# def load_rgb(path: Path) -> torch.Tensor:          # (1,3,H,W) float32 0-1
#     img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
#     img = torch.from_numpy(img).float().permute(2,0,1) / 255.
#     return img.unsqueeze(0)

# def load_mask(path: Path) -> torch.Tensor:         # (1,1,H,W) float32 0/1
#     m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
#     m = (m > 127).astype(np.float32)               # binarise
#     m = torch.from_numpy(m).unsqueeze(0).unsqueeze(0)
#     return m

# def make_synthetic(H=224, W=224):
#     rgb  = torch.zeros(1,3,H,W)
#     mask = torch.zeros(1,1,H,W)
#     for y in range(H):
#         rgb[0,0,y]     = y/H              # red ↗
#         rgb[0,1,:,y]   = y/W              # green ↗
#     mask[:,:, H//4:H//4*3, W//4:W//4*3] = 1
#     return rgb, mask

# # ──────────────────────────────────── 1) load / make a test RGB & mask pair
# if args.rgb and args.mask:
#     rgb, mask = load_rgb(args.rgb), load_mask(args.mask)
#     print(f"loaded images → RGB {tuple(rgb.shape)}, mask {tuple(mask.shape)}")
# else:
#     print("⚠  No --rgb/--mask supplied → using synthetic example.")
#     rgb, mask = make_synthetic()

# B,_,H,W = rgb.shape
# assert mask.shape == (B,1,H,W), "mask dims must match RGB H,W"

# batch = {
#     "camera0_main_rgb":  rgb.clone(),
#     "camera0_main_mask": mask.clone()
# }

# # ──────────────────────────────────── 2) build ImageAugmentation instance
# from augmentation import ImageAugmentation     # ← your class

# shape_meta = {
#     "obs": {
#         "camera0_main_rgb":  {"shape": [3,H,W], "type": "rgb"},
#         "camera0_main_mask": {"shape": [1,H,W], "type": "mask"},
#     }
# }

# transforms_cfg = [
#     OmegaConf.create({"type": "RandomCrop", "ratio": 0.6}),
#     torchvision.transforms.ColorJitter(brightness=0.4, contrast=0.4)
# ]

# augment = ImageAugmentation(shape_meta, transforms_cfg)

# # ──────────────────────────────────── 3) apply transforms
# aug = augment.apply({k:v.clone() for k,v in batch.items()})
# aug_rgb  = aug["camera0_main_rgb"][0]          # (3,h,w)
# aug_mask = aug["camera0_main_mask"][0,0]       # (h,w)

# # ──────────────────────────────────── 4) helper to (H,W,3) numpy
# def to_hw3(t):
#     if torch.is_tensor(t): t = t.cpu()
#     if t.ndim==3: img = t.permute(1,2,0).numpy()
#     elif t.ndim==2: img = t.numpy()[...,None].repeat(3,2)
#     else: raise ValueError
#     return np.clip(img,0,1)

# rgb_img      = to_hw3(rgb[0])
# mask_img     = to_hw3(mask[0,0])
# aug_rgb_img  = to_hw3(aug_rgb)
# aug_mask_img = to_hw3(aug_mask)

# # ──────────────────────────────────── 5) overlay for quick alignment check
# def overlay(red_mask, rgb_img, alpha=0.35):
#     red = np.zeros_like(rgb_img); red[...,0]=1
#     m3  = red_mask[...,None]                  # (h,w,1)
#     return (1-alpha*m3)*rgb_img + alpha*m3*red

# overlay_before = overlay(mask_img[...,0],  rgb_img)
# overlay_after  = overlay(aug_mask_img[...,0], aug_rgb_img)

# # ──────────────────────────────────── 6) visual grid & save
# fig,axes = plt.subplots(2,2,figsize=(8,8))
# for ax in axes.ravel(): ax.axis('off')

# axes[0,0].imshow(rgb_img);           axes[0,0].set_title('orig RGB')
# axes[0,1].imshow(aug_rgb_img);       axes[0,1].set_title('aug  RGB')
# axes[1,0].imshow(overlay_before);    axes[1,0].set_title('orig overlay')
# axes[1,1].imshow(overlay_after);     axes[1,1].set_title('aug  overlay')

# plt.tight_layout(); plt.savefig(args.out, dpi=150)
# print(f"✓ saved visual check → {args.out}")

# # ──────────────────────────────────── 7) tiny numeric sanity-check
# orig_nonzero = mask.sum().item()
# aug_nonzero  = aug_mask.sum().item()
# same_crop    = (aug_nonzero < orig_nonzero) and aug_nonzero > 0
# print(f"✓ crop reduced mask pixels: {same_crop}  "
#       f"({int(orig_nonzero)} → {int(aug_nonzero)})")