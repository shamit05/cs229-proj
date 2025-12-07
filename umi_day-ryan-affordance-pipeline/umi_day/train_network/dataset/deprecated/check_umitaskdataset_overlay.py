# check_umitaskdataset_overlay.py  ────────────────────────────────────
import argparse, matplotlib.pyplot as plt, torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, DictConfig
from datetime import datetime                # new

from umi_day.train_network.dataset.umi_task_dataset import UmiTaskDataset
from umi_day.train_network.model.language.language_embedding import LanguageEmbedding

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
# 2) Build the dataset and grab one sample
# ---------------------------------------------------------------------

ds = UmiTaskDataset(
    shape_meta         = shape_meta,
    dataset_path       = args.rb,
    language_embedding = LanguageEmbedding("sentence-transformers/sentence-t5-base"),
    include_labels     = False,
    sample_type = "episode",
)
print("dataset legnth", len(ds))

sample = ds[5]                     # first sequence
rgb   = sample["obs"]["camera0_main_rgb"][0]   # (C,224,224)
mask  = sample["obs"]["camera0_main_mask"][0]  # (1,224,224)
print("✓ tensor shapes:", rgb.shape, mask.shape)
print("✓ value ranges :", rgb.min().item(), rgb.max().item(),
                          mask.min().item(), mask.max().item())


# ------------------------------------------------------------------
# 3)  Render a video of the entire sequence with mask overlay
# ------------------------------------------------------------------
import cv2, numpy as np, os

OUT_MP4   = "overlay.mp4"
FPS       = 30
ALPHA     = 0.35                      # mask opacity (0-1)

rgb_seq  = sample["obs"]["camera0_main_rgb"]   # (T,3,224,224) float32 [0,1]
mask_seq = sample["obs"]["camera0_main_mask"]  # (T,1,224,224) float32 {0,1}

T, _, H, W = rgb_seq.shape
vw = cv2.VideoWriter(
        OUT_MP4,
        cv2.VideoWriter_fourcc(*"avc1"),
        FPS, (W, H)
     )
print(T)

for t in range(T):
    rgb  = (rgb_seq[t] * 255).byte().permute(1, 2, 0).numpy()       # → H,W,3  uint8
    m    = (mask_seq[t, 0] > 0).numpy()                             # → H,W    bool

    # ----- overlay red onto a copy of the frame -----
    frame = rgb.copy()
    frame[m] = (1.0 - ALPHA) * frame[m] + ALPHA * np.array([0, 255, 0])

    vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))   # RGB→BGR for OpenCV

vw.release()
print(f"saved → {os.path.abspath(OUT_MP4)}")
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# 4)  Render a video of the entire sequence with keypoint overlay (pipeline identical to mask)
# ------------------------------------------------------------------
keypoint_key = "camera0_main_keypoint"
print(sample["obs"].keys())
if keypoint_key in sample["obs"]:
    rgb_kp   = sample["obs"]["camera0_main_rgb"][0]   # (C,224,224)
    keypoint = sample["obs"][keypoint_key][0]           # (1,224,224)
    print("✓ keypoint tensor shapes:", rgb_kp.shape, keypoint.shape)
    print("✓ keypoint value ranges :", rgb_kp.min().item(), rgb_kp.max().item(),
                                      keypoint.min().item(), keypoint.max().item())

    rgb_seq_kp  = sample["obs"]["camera0_main_rgb"]        # (T,3,224,224) float32 [0,1]
    keypoint_seq = sample["obs"][keypoint_key]              # (T,1,224,224) float32

    OUT_KP_MP4   = "overlay_keypoint.mp4"
    vw_kp = cv2.VideoWriter(
            OUT_KP_MP4,
            cv2.VideoWriter_fourcc(*"avc1"),
            FPS, (W, H)
         )
    for t in range(T):
        rgb  = (rgb_seq_kp[t] * 255).byte().permute(1, 2, 0).numpy()       # → H,W,3  uint8
        kp   = (keypoint_seq[t, 0] > 0).numpy()                            # → H,W    bool
        frame = rgb.copy()
        frame[kp] = (1.0 - ALPHA) * frame[kp] + ALPHA * np.array([255, 0, 0])
        vw_kp.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))   # RGB→BGR for OpenCV
    vw_kp.release()
    print(f"saved → {os.path.abspath(OUT_KP_MP4)}")
else:
    print(f"Keypoint mask key '{keypoint_key}' not found in sample['obs'].")
# ------------------------------------------------------------------
