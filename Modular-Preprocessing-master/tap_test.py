#!/usr/bin/env python3
# tapnext_mask36_select_afterN_dynamicmask_with_centroid_and_selected_export.py
# - Per-frame gripper mask (built from PKL widths) overlaid each frame
# - Robust PKL reader that handles stream-of-floats OR a single list/ndarray
# - Aligns/interpolates widths to video length (T)
# - Samples 36 points at frame 0 (FPS), runs TAPNext online tracking
# - At SHOW_SELECTED_FROM_FRAME (human-counted), selects the visible keypoint
#   closest to that frame's mask centroid; from that frame onward, only that keypoint is drawn
# - Uses draw_mask[K,T] to guarantee the switch
# - Draws a big top banner with debug text (always visible)
# - Draws the per-frame gripper centroid as a magenta crosshair
# - Prints: all frame-0 keypoints; selected keypoint info
# - Returns & optionally saves: selected keypoint's pred_tracks/pred_visible across all frames

import os
import cv2
import pickle
import numpy as np
import torch
from typing import Optional, Tuple, Dict, List, Union
from tapnet.tapnext import tapnext_torch
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
from tapnet.tapnext.tapnext_torch import TAPNext
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
from tap_utils import TAPUtils

# Mask moved to external file
from masks import Mask
from streak_finder import StreakFinder
from streak import Streak
from utils import Utils

# ============================== CONFIG ========================================
CONFIG = {
    # I/O
    "VIDEO_PATH": "/local/real/jgoler/demonstration/2025-07-28T18-54-41.338Z_93782_jack-ryan-testenv-testobj_demonstration_right_rgb.mp4",
    "CKPT_PATH":  "/local/real/jgoler/demo_preprocessing/checkpoints/bootstapnext_ckpt.npz",
    "OUT_PATH":   "tracked_mask36_select_afterN_dynamicmask_centroid_selected.mp4",

    # Save selected keypoint arrays (set to None to skip)
    "SAVE_SELECTED_NPZ": "selected_keypoint_outputs.npz",

    # Per-frame gripper widths PKL
    "GRIPPER_WIDTHS_PKL": "/local/real/jgoler/demonstration/gripper_widths.pkl",
    "FULLY_OPEN_WIDTH": 0.08656666,    # meters → px reference at top

    # Mask width scaling (1.0 = true-to-measurement; <1.0 narrows the mask)
    "MASK_WIDTH_SCALE": 0.7,

    # TAPNext / model
    "MODEL_H": 256,
    "MODEL_W": 256,
    "DEVICE":  "cuda",

    # Sampling
    "NUM_POINTS": 36,
    "FPS_SEED": 0,

    # Visualization
    "OUTPUT_FPS": 30,
    "POINT_RADIUS": 5,
    "MASK_ALPHA": 0.3,                 # transparency for mask overlay (0..1)
    "SHOW_SELECTED_FROM_FRAME": 174,    # human-counted (60th frame)

    # Mask geometry
    "EXTEND_UP_RATIO": 0.05,           # move the mask’s top upward by 5% of H

    # Video loading
    "MAX_FRAMES": None,                # int or None
}
# ==============================================================================

# ------------------------------ Visualization --------------------------------
def save_tracks_video(video_path: str,
                      tracks_xy: np.ndarray,
                      visible: Optional[np.ndarray],
                      out_path: str,
                      fps: int = 30,
                      radius: int = 5,
                      mask_sequence: Optional[List[np.ndarray]] = None,
                      centroids_xy: Optional[np.ndarray] = None,  # (T,2) float (x,y)
                      mask_alpha: float = 0.3,
                      draw_mask_matrix: Optional[np.ndarray] = None,  # [K,T] bool
                      selected_track_idx: Optional[int] = None,
                      switch_idx: Optional[int] = None) -> None:
    """
    - Overlays per-frame mask if provided
    - Draws per-frame centroid (magenta crosshair) if provided
    - Draws points strictly according to draw_mask_matrix[k,t] AND visibility
    - Paints a thick top banner with debug text on EVERY frame (guaranteed visible)
    """
    print(">>> USING save_tracks_video WITH BANNER DEBUG + CENTROID")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (W, H))

    K, T, _ = tracks_xy.shape
    rng = np.random.default_rng(12345)
    colors = [tuple(map(int, rng.integers(0, 255, size=3))) for _ in range(K)]
    selected_color = (0, 255, 255)  # yellow

    assert draw_mask_matrix is not None and draw_mask_matrix.shape == (K, T), \
        f"draw_mask_matrix must be shape {(K,T)}, got {None if draw_mask_matrix is None else draw_mask_matrix.shape}"

    frame_idx = 0
    while frame_idx < T:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        # 1) Per-frame mask overlay
        if mask_sequence is not None and len(mask_sequence) > 0:
            m = mask_sequence[min(frame_idx, len(mask_sequence)-1)]
            if m.shape != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            mask_color = np.zeros((H, W, 3), dtype=np.uint8)
            mask_color[m > 0] = (0, 0, 255)  # red
            frame_bgr = cv2.addWeighted(mask_color, float(mask_alpha), frame_bgr, 1.0 - float(mask_alpha), 0)

        # 2) Draw centroid (magenta crosshair)
        if centroids_xy is not None and len(centroids_xy) > 0:
            cx, cy = centroids_xy[min(frame_idx, len(centroids_xy)-1)]
            cx_i, cy_i = int(round(cx)), int(round(cy))
            if 0 <= cx_i < W and 0 <= cy_i < H:
                try:
                    cv2.drawMarker(frame_bgr, (cx_i, cy_i), (255, 0, 255),
                                   markerType=cv2.MARKER_TILTED_CROSS, markerSize=16, thickness=2, line_type=cv2.LINE_AA)
                except AttributeError:
                    cv2.line(frame_bgr, (cx_i-10, cy_i), (cx_i+10, cy_i), (255, 0, 255), 2, cv2.LINE_AA)
                    cv2.line(frame_bgr, (cx_i, cy_i-10), (cx_i, cy_i+10), (255, 0, 255), 2, cv2.LINE_AA)

        # 3) Draw points strictly via draw_mask_matrix & visibility
        for k in range(K):
            if not draw_mask_matrix[k, frame_idx]:
                continue
            if visible is not None and not bool(visible[k, frame_idx, 0]):
                continue
            xi, yi = map(int, tracks_xy[k, frame_idx])
            if 0 <= xi < W and 0 <= yi < H:
                color = selected_color if (selected_track_idx is not None and k == selected_track_idx and switch_idx is not None and frame_idx >= switch_idx) else colors[k]
                cv2.circle(frame_bgr, (xi, yi), radius, color, -1)

        # 4) BIG TOP BANNER with debug text
        banner_h = max(48, int(0.06 * H))
        cv2.rectangle(frame_bgr, (0, 0), (W, banner_h), (0, 0, 0), thickness=-1)
        txt = f"frame={frame_idx}  selected={selected_track_idx}  switch@={switch_idx}"
        font_scale = max(0.8, min(2.0, banner_h / 36.0))
        cv2.putText(frame_bgr, txt, (12, int(banner_h * 0.75)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame_bgr)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"[save_tracks_video] wrote: {out_path}")

def run_model(model, segment: np.ndarray, pixel_locations: Optional[List[Tuple[int, int]]], gripper_widths: List[float]) -> Dict[str, np.ndarray]:
    tap_utils = TAPUtils()
    mask_maker = Mask()
    result = {}
    print(f"In run_model")
    print(f"segment shape: {segment.shape}")
    print(f"pixel_locations: {pixel_locations}")
    if pixel_locations is None:
        tap_utils = TAPUtils()
        sub_segment = segment[:10]
        gripper_widths_sub = gripper_widths[:10]
        sub_segment = sub_segment[::-1]
        gripper_widths_sub = gripper_widths_sub[::-1]

        gripper_width_m0 = gripper_widths_sub[0]
        gripper_width_m1 = gripper_widths_sub[-1]
        mask0 = mask_maker.create_gripper_mask(gripper_width_m=gripper_width_m0, fully_open_width=0.08656666, H=segment.shape[1], W=segment.shape[2], extend_up_ratio=0.05, mask_width_scale=0.7)
        mask1 = mask_maker.create_gripper_mask(gripper_width_m=gripper_width_m1, fully_open_width=0.08656666, H=segment.shape[1], W=segment.shape[2], extend_up_ratio=0.05, mask_width_scale=0.7)
        centroid = mask_maker.centroid_from_mask(mask1)
        kps_xy_orig = mask_maker.uniform_points_in_mask(mask0, K=36, seed=0)
        result = tap_utils.track_tapnext_from_points_single_lastframe(model, sub_segment, pixel_locations_xy=kps_xy_orig, selection_target_xy_last=centroid, debug_video_path=f"debug_video_test.mp4", seed_mask_frame0=mask0)
    
    return result

        
# ----------------------------------- Main ------------------------------------
def main():
    utils = Utils()
    tap_utils = TAPUtils()
    processed_streaks = {}
    streak_finder = StreakFinder(video_path="/local/real/jgoler/demonstration/2025-07-28T18-54-41.338Z_93782_jack-ryan-testenv-testobj_demonstration_right_rgb.mp4", gripper_closed_frames_file="/local/real/jgoler/demonstration/gripper_closed_frames.txt", gripper_widths_pkl_path="/local/real/jgoler/demonstration/gripper_widths.pkl")
    utils = Utils()
    streaks = streak_finder.create_streaks()
    print(streaks)
    cfg = CONFIG
    model = tapnext_torch.TAPNext(image_size=(256, 256))
    model = restore_model_from_jax_checkpoint(model, cfg["CKPT_PATH"])
    model.to('cuda')

    for streak in streaks:
        print(streak)
        video = utils.load_data(streak.path)
        forward_segment = video[streak.first_closed_frame_idx:streak.end_idx]
        forward_gripper_widths = streak_finder.read_gripper_widths_pkl()[streak.first_closed_frame_idx:streak.end_idx]
        backward_segment = video[streak.first_closed_frame_idx - 1::-1][:streak.first_closed_frame_idx - streak.start_idx]
        backward_gripper_widths = streak_finder.read_gripper_widths_pkl()[streak.first_closed_frame_idx - streak.start_idx:streak.first_closed_frame_idx - streak.end_idx]

        with torch.inference_mode():
            print(f"Running forward model")
            forward_result = run_model(model, forward_segment, streak.pixel_locations, forward_gripper_widths)
        with torch.inference_mode():
            print(f"Running backward model")
            backward_result = run_model(model, backward_segment, streak.pixel_locations, backward_gripper_widths)
    print(f"final result: {forward_result}")

        


if __name__ == "__main__":
    main()
