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
from visualizer import TapVisualizer
import tempfile

# Mask moved to external file
from masks import Mask
from streak_finder import StreakFinder
from streak import Streak
from utils import Utils
import zarr

# ============================== CONFIG ========================================
CONFIG = {
    # I/O
    "VIDEO_PATH": "/local/real/jgoler/right_rgb.mp4",
    "CKPT_PATH":  "/local/real/jgoler/demo_preprocessing/checkpoints/bootstapnext_ckpt.npz",
    "OUT_PATH":   "tracked_mask36_select_afterN_dynamicmask_centroid_selected.mp4",

    # Save selected keypoint arrays (set to None to skip)
    "SAVE_SELECTED_NPZ": "selected_keypoint_outputs.npz",

    # Per-frame gripper widths PKL
    "GRIPPER_WIDTHS_PKL": "/local/real/jgoler/gripper_widths.pkl",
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


def run_model(model, segment: np.ndarray, pixel_locations: Optional[List[Tuple[int, int]]], gripper_widths: List[float], chunk_size: int = 170, overlap: int = 5) -> Dict[str, np.ndarray]:
    tap_utils = TAPUtils()
    utils = Utils()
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
        result = tap_utils.track_tapnext_from_points_single_lastframe(model, sub_segment, pixel_locations_xy=kps_xy_orig, selection_target_xy_last=centroid, seed_mask_frame0=mask0)
        results_correct_order = {k: v[::-1] for k, v in result.items()}
        tracking_start_coord = results_correct_order["pred_tracks"][9]
        second_dict = run_model(model, segment[10:], pixel_locations=[tracking_start_coord], gripper_widths=gripper_widths[10:])
        combined_result = utils.concat_track_dicts(results_correct_order, second_dict)
        return combined_result
    if pixel_locations is not None:
        print(f"Running single point model")
        return tap_utils.track_tapnext_single_point_chunked(model, segment, pixel_locations[0], chunk_size=chunk_size, overlap=overlap)
    
    return result

def main():
    utils = Utils()
    visualizer = TapVisualizer()
    processed_streaks = {}
    streak_finder = StreakFinder(video_path="/local/real/jgoler/right_rgb.mp4", gripper_closed_frames_file="/local/real/jgoler/gripper_closed_frames.txt", gripper_widths_pkl_path="/local/real/jgoler/gripper_widths.pkl")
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
        forward_gripper_widths = utils.read_gripper_widths_pkl(streak.gripper_width_path)[streak.first_closed_frame_idx:streak.end_idx]
        backward_segment = video[streak.first_closed_frame_idx - 1::-1][:streak.first_closed_frame_idx - streak.start_idx]
        backward_gripper_widths = utils.read_gripper_widths_pkl(streak.gripper_width_path)[streak.first_closed_frame_idx - streak.start_idx:streak.first_closed_frame_idx - streak.end_idx]

        with torch.inference_mode():
            print(f"Running forward model")
            forward_result = run_model(model, forward_segment, streak.pixel_locations, forward_gripper_widths)
        with torch.inference_mode():
            print(f"Running backward model")
            backward_result = run_model(model, backward_segment, streak.pixel_locations, backward_gripper_widths)
            correct_order_backward_result = {k: v[::-1] for k, v in backward_result.items()}
        final_streak_result = utils.concat_track_dicts(correct_order_backward_result, forward_result)
        tmp_output_path = tempfile.mkdtemp(suffix=f".zarr")
        utils.save_group_as_zarr(final_streak_result, tmp_output_path)
        processed_streaks[streak.start_idx] = tmp_output_path

    utils.concatenate_zarr_groups(zarr_paths=processed_streaks, keys=["pred_tracks", "pred_visible"], output_path=f"final_streak_result.zarr")
    padded_output_path = "final_result_padded.zarr"
    utils.pad_zarr_to_video_length(f"final_streak_result.zarr", ["pred_tracks", "pred_visible"], video.shape[0], padded_output_path)
    pred_tracks = zarr.open(padded_output_path, mode='r')['pred_tracks']
    pred_visible = zarr.open(padded_output_path, mode='r')['pred_visible']
    visualizer.create_tracking_video(video, pred_tracks, pred_visible, f"final_result.mp4")




if __name__ == "__main__":
    main()
