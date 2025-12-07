# inference_server.py

from typing import Optional, Tuple, Dict, List
import numpy as np
import zarr
import abc
import torch
import tempfile
import os

from tapnet.tapnext import tapnext_torch
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
from tap_utils import TAPUtils
from visualizer import TapVisualizer, SAMVisualizer, Visualizer  # noqa: F401
from streak import Streak
from streak_finder import StreakFinder  # noqa: F401
from sam2.build_sam import build_sam2_video_predictor  # noqa: F401
from masks import Mask
from utils import Utils

import torch.nn.functional as F  # noqa: F401
from torchvision.transforms import Compose  # noqa: F401
from transformers import AutoProcessor, AutoModelForDepthEstimation  # noqa: F401
from PIL import Image  # noqa: F401
import cv2
import shutil
import numcodecs


# ------------------------------ Base Server -----------------------------------
class InferenceServer(abc.ABC):
    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        overwrite: bool = False,
        copy_on_backward: bool = True,  # default True to avoid negative-stride tensors
    ):
        assert chunk_size > 0, "chunk_size must be > 0"
        assert 0 <= overlap < chunk_size, "overlap must be in [0, chunk_size)"
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.device = device
        self.overwrite = overwrite
        self.copy_on_backward = copy_on_backward

    def __call__(self, streak: Streak, disable_tracking: Tuple[bool, bool] = (False, False)) -> str:
        """
        Processes a single streak:
          - Splits into backward part [start_idx .. first_closed_frame_idx-1] (then reversed)
            and forward part [first_closed_frame_idx .. end_idx-1]
          - Slices the gripper widths in the same way (and reverses for the backward part)
          - Calls run_model() for each part, then stitches results (backward reversed back)
          - Saves a Zarr group with the outputs and returns the temp path
        """
        utils = Utils()
        data = utils.load_data(streak.path)  # [T,H,W,3]
        print(f"In call, data shape: {data.shape}")

        # Optional pixel location bounds check (if provided)
        if streak.pixel_locations is not None:
            px, py = streak.pixel_locations
            assert (
                0 <= px < data.shape[2] and 0 <= py < data.shape[1]
            ), f"Pixel location {streak.pixel_locations} is out of bounds for data of shape {data.shape}"

        # ----- Read full widths and slice to the streak -----
        # Expect Utils to provide this helper
        full_widths = utils.read_gripper_widths_pkl(streak.gripper_width_path)
        assert len(full_widths) >= data.shape[0], (
            f"Widths length ({len(full_widths)}) shorter than video frames ({data.shape[0]})."
        )

        # Streak bounds sanity
        assert 0 <= streak.start_idx < streak.end_idx <= data.shape[0], (
            f"Bad streak bounds: start={streak.start_idx}, end={streak.end_idx}, T={data.shape[0]}"
        )
        assert streak.start_idx <= streak.first_closed_frame_idx <= streak.end_idx, (
            f"Bad first_closed_frame_idx={streak.first_closed_frame_idx} for streak [{streak.start_idx}, {streak.end_idx})"
        )

        widths_streak = full_widths[streak.start_idx:streak.end_idx]
        rel_first = streak.first_closed_frame_idx - streak.start_idx  # index of first-closed inside streak
        rel_first = int(np.clip(rel_first, 0, len(widths_streak)))   # guard

        # ----- Build frame segments -----
        forward_segment  = data[streak.first_closed_frame_idx:streak.end_idx]              # [fc:end)
        backward_segment = data[streak.start_idx:streak.first_closed_frame_idx][::-1]      # [start:fc) reversed

        # ----- Build matching widths (mirror the segments, reverse for backward) -----
        forward_gripper_widths  = widths_streak[rel_first:]          # [fc:end)
        backward_gripper_widths = widths_streak[:rel_first][::-1]    # [start:fc) reversed

        # Sanity checks to avoid any length mismatch downstream
        assert forward_segment.shape[0] == len(forward_gripper_widths), (
            f"Forward frames ({forward_segment.shape[0]}) != forward widths ({len(forward_gripper_widths)})"
        )
        assert backward_segment.shape[0] == len(backward_gripper_widths), (
            f"Backward frames ({backward_segment.shape[0]}) != backward widths ({len(backward_gripper_widths)})"
        )

        # ----- Forward pass -----
        with torch.inference_mode():
            forward_result = self.run_model(
                forward_segment,
                streak.pixel_locations,
                forward_gripper_widths,
                disable_tracking[0],
                supervision="place_supervision"
            )

        # ----- Backward pass (optionally copy to make C-contiguous) -----
        if self.copy_on_backward:
            backward_segment = backward_segment.copy()

        with torch.inference_mode():
            backward_result = self.run_model(
                backward_segment,
                streak.pixel_locations,
                backward_gripper_widths,
                disable_tracking[1],
                supervision="pick_supervision"
            )
            # reverse time back to original order
            # For multi-point format: (1, T, 2) -> reverse along time axis (axis 1)
            print(f"[DEBUG] Before reversal - backward_result shapes:")
            for k, v in backward_result.items():
                print(f"  {k}: {v.shape}")
            
            # Properly reverse time for multi-point format
            reversed_backward_result = {}
            for k, v in backward_result.items():
                if v.ndim == 3:  # (1, T, 2) or (N, T, 2)
                    reversed_backward_result[k] = v[:, ::-1, :]  # Reverse time axis (axis 1)
                elif v.ndim == 2:  # (1, T) or (N, T)
                    reversed_backward_result[k] = v[:, ::-1]     # Reverse time axis (axis 1)
                else:  # Fallback for unexpected shapes
                    reversed_backward_result[k] = v[::-1]
            backward_result = reversed_backward_result
            
            print(f"[DEBUG] After reversal - backward_result shapes:")
            for k, v in backward_result.items():
                print(f"  {k}: {v.shape}")

        # ----- Stitch backward + forward -----
        print(f"[DEBUG] Before concatenation:")
        print(f"  backward_result shapes: {[(k, v.shape) for k, v in backward_result.items()]}")
        print(f"  forward_result shapes: {[(k, v.shape) for k, v in forward_result.items()]}")
        
        final_streak_result = utils.concat_track_dicts(backward_result, forward_result)
        
        print(f"[DEBUG] After concatenation:")
        print(f"  final_streak_result shapes: {[(k, v.shape) for k, v in final_streak_result.items()]}")

        # ----- Create primitive-separated zarr -----
        tmp_output_path = tempfile.mkdtemp(suffix=".zarr")
        
        # Extract pick and place data from the concatenated result
        pick_tracks = backward_result["pred_tracks"]  # (1, T_pick, 2)
        pick_visible = backward_result["pred_visible"]  # (1, T_pick)
        place_tracks = forward_result["pred_tracks"]   # (N_place, T_place, 2)
        place_visible = forward_result["pred_visible"] # (N_place, T_place)
        
        # Get frame shape from the original data
        frame_shape = (data.shape[1], data.shape[2])  # (H, W)
        
        # Create the primitive-separated zarr (no padding for individual streaks)
        utils.create_primitive_separated_zarr(
            pick_tracks=pick_tracks,
            pick_visible=pick_visible,
            place_tracks=place_tracks,
            place_visible=place_visible,
            frame_shape=frame_shape,
            first_closed_frame_idx=rel_first,  # relative to streak start
            total_video_frames=None,  # No padding for individual streaks
            output_path=tmp_output_path
        )
        
        return tmp_output_path

    @abc.abstractmethod
    def run_model(
        self,
        segment: np.ndarray,
        pixel_locations: Optional[List[Tuple[int, int]]] = None,
        gripper_widths: Optional[List[float]] = None,
        disable_tracking: Optional[bool] = False,
        supervision: Optional[str] = "pick_supervision"
    ) -> Dict[str, np.ndarray]:
        raise NotImplementedError("Model not implemented")


# ----------------------- DepthAnything (optional) -----------------------------
class DepthAnythingInferenceServer(InferenceServer):
    def __init__(self, model_name: str = "depth-anything/Depth-Anything-V2-Small-hf", **kwargs):
        kwargs["copy_on_backward"] = True
        super().__init__(**kwargs)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_name, use_fast=True)

    def run_model(
        self,
        segment: np.ndarray,
        pixel_locations: Optional[List[Tuple[int, int]]] = None,
        gripper_widths: Optional[List[float]] = None,
        disable_tracking: Optional[bool] = False,
        supervision: Optional[str] = "pick_supervision"
    ) -> Dict[str, np.ndarray]:
        assert pixel_locations is None, "Pixel location is not supported for DepthAnything"

        all_depths = []
        T = segment.shape[0]
        for start_idx in range(0, T, self.chunk_size):
            end_idx = min(start_idx + self.chunk_size, T)
            chunk_np = segment[start_idx:end_idx]  # [L,H,W,3] uint8

            inputs = self.processor(images=[f for f in chunk_np], return_tensors="pt")
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            outputs = self.model(**inputs)

            pred_depth = outputs.predicted_depth.squeeze(1) if outputs.predicted_depth.ndim == 4 else outputs.predicted_depth
            pred_depth = pred_depth.detach().cpu().numpy()  # (L,H,W)
            depths = np.expand_dims(pred_depth, axis=-1)    # (L,H,W,1)
            all_depths.append(depths)

        full_depths = np.concatenate(all_depths, axis=0)  # (T,H,W,1)
        return {"depths": full_depths}


# ---------------------------- TAPNext Server ----------------------------------
class TAPNextInferenceServer(InferenceServer):
    def __init__(
        self,
        ckpt_path: str = "/local/real/jgoler/demo_preprocessing/checkpoints/bootstapnext_ckpt.npz",
        image_size: Tuple[int, int] = (256, 256),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = tapnext_torch.TAPNext(image_size=image_size)
        self.model = restore_model_from_jax_checkpoint(self.model, ckpt_path)
        self.model.to(self.device).eval()
        self.tap_utils = TAPUtils()
        self.mask_maker = Mask()

    def run_model(
        self,
        segment: np.ndarray,
        pixel_locations: Optional[List[Tuple[int, int]]] = None,
        gripper_widths: Optional[List[float]] = None,
        disable_tracking: Optional[bool] = False,
        supervision: Optional[str] = "pick_supervision"
    ) -> Dict[str, np.ndarray]:
        """
        If pixel_locations is None:
          1) Take a short reversed prefix (up to 15 frames),
          2) Seed many points (from a mask built with gripper_widths),
          3) Select the point closest to centroid at the last frame of that reversed prefix,
          4) Flip time back, then
          5) Track the selected single point across the remainder using CHUNKED single-point tracker.
        Else:
          Track the given single point across the whole segment using CHUNKED single-point tracker.
        """
        utils = Utils()
        T = segment.shape[0]
        if T == 0:
            return {"pred_tracks": np.zeros((0, 2), dtype=np.float32),
                    "pred_visible": np.zeros((0, 1), bool)}
        elif disable_tracking:
            return {"pred_tracks": np.zeros((T, 2), dtype=np.float32),
                    "pred_visible": np.zeros((T, 1), bool)}


        if supervision == "pick_supervision":
            if pixel_locations is None:
                if gripper_widths is None:
                    raise ValueError("gripper_widths required when pixel_locations is None")
                if len(gripper_widths) != T:
                    raise ValueError(f"segment length ({T}) and gripper_widths length ({len(gripper_widths)}) must match")
                
                # Use up to first 15 frames for the reversed short-pass
                sub_len = min(15, T)
                sub_segment = segment[:sub_len][::-1]              # reverse
                gripper_widths_sub = gripper_widths[:sub_len][::-1]

                # Masks & centroid at original resolution
                H, W = segment.shape[1], segment.shape[2]
                # seed at reversed-frame 0 (orig t=sub_len-1)
                g0 = float(gripper_widths_sub[0])
                # centroid at reversed-frame last (orig t=0)
                g_last = float(gripper_widths_sub[-1])

                mask0 = self.mask_maker.create_gripper_mask(
                    gripper_width_m=g0,
                    fully_open_width=0.08656666,
                    H=H, W=W,
                    extend_up_ratio=0.05,
                    mask_width_scale=0.1,
                )
                mask_last = self.mask_maker.create_gripper_mask(
                    gripper_width_m=g_last,
                    fully_open_width=0.08656666,
                    H=H, W=W,
                    extend_up_ratio=0.05,
                    mask_width_scale=0.7,
                )
                centroid = self.mask_maker.centroid_from_mask(mask_last)
                kps_xy_orig = self.mask_maker.uniform_points_in_mask(mask0, K=50, seed=0)

                # Track many→one on reversed short-pass
                print(f"\n[run_model] reversed-prefix selection: sub_len={sub_len}")
                res_rev = self.tap_utils.track_tapnext_from_points_single_lastframe(
                    self.model,
                    sub_segment,
                    pixel_locations_xy=kps_xy_orig,
                    selection_target_xy_last=centroid,
                    seed_mask_frame0=mask0,
                )
                # Return to forward time for the prefix
                res_first = {k: v[::-1] for k, v in res_rev.items()}

                # The seed for the remainder is the last position of the forward-ordered prefix
                seed_xy = res_first["pred_tracks"][sub_len - 1]  # (x,y)

                # Now chunked single-point over the remainder
                if sub_len < T:
                    print(f"[run_model] chunked single-point from t={sub_len}..{T-1}")
                    
                    rest = self.tap_utils.track_tapnext_single_point_chunked(
                        self.model,
                        segment[sub_len:],
                        pixel_xy=(float(seed_xy[0]), float(seed_xy[1])),
                        chunk_size=self.chunk_size,
                        overlap=self.overlap,
                    )
                    
                    out = utils.concat_track_dicts(res_first, rest)
                else:
                    out = res_first

                # The concat_track_dicts function already converts to multi-point format
                # pred_tracks: (1, T, 2) - already correct
                # pred_visible: (1, T, 1) -> (1, T) - need to squeeze the last dimension
                print(f"[DEBUG] out['pred_tracks'] shape: {out['pred_tracks'].shape}")
                print(f"[DEBUG] out['pred_visible'] shape: {out['pred_visible'].shape}")
                
                print(f"[DEBUG] Pick supervision result coordinates (first 5 frames):")
                print(f"  pred_tracks: {out['pred_tracks'][0, :5, :]}")
                print(f"  pred_visible: {out['pred_visible'][0, :5]}")
                
                return {
                    "pred_tracks": out["pred_tracks"],  # Already (1, T, 2)
                    "pred_visible": out["pred_visible"].squeeze(-1)  # (1, T, 1) -> (1, T)
                }

            # pixel_locations provided → chunked single-point across whole segment
            print(f"[run_model] chunked single-point across entire segment, T={T}")
            
            result = self.tap_utils.track_tapnext_single_point_chunked(
                self.model,
                segment,
                pixel_xy=pixel_locations[0],  # (x,y)
                chunk_size=self.chunk_size,
                overlap=self.overlap,
            )
            
            # Convert single-point format to multi-point format
            print(f"[DEBUG] result['pred_tracks'] shape: {result['pred_tracks'].shape}")
            print(f"[DEBUG] result['pred_visible'] shape: {result['pred_visible'].shape}")
            
            # result should be in single-point format: (T, 2) and (T, 1)
            T_actual = result["pred_tracks"].shape[0]
            return {
                "pred_tracks": result["pred_tracks"].reshape(1, T_actual, 2),  # (T, 2) -> (1, T, 2)
                "pred_visible": result["pred_visible"].reshape(1, T_actual)    # (T, 1) -> (1, T)
            }

        elif supervision == "place_supervision":
            print("In place supervision flow")
            image_size = (256, 256)
            grid_rows, grid_cols = 50, 50
            T, H, W, _ = segment.shape
            seed_frame_idx = T - 1
            num_backward_frames = T - 1
            
            lower_y = H
            upper_y = int(0.6 * H)
            left_x = int(0.25 * W)
            right_x = int(0.75 * W)
            box = self.tap_utils.make_roi_box(H, W, left_x, upper_y, right_x, lower_y)

            points_seed = self.tap_utils.generate_grid_points_in_box(*box, rows=grid_rows, cols=grid_cols)
            print(f"Seeding {len(points_seed)} points inside box {box}")

            chunk_size = 500
            overlap = 5
            point_batch_size = 64
            use_autocast = True

            start_idx = max(0, seed_frame_idx - num_backward_frames + 1)
            end_idx = seed_frame_idx + 1
            sub_video = segment[start_idx:end_idx]
            video_rev = sub_video[::-1]

            (tracks, visible) = self.tap_utils.track_points_backwards_chunked_multipoint(
                model=self.model,
                video_rev=video_rev,
                points_seed=points_seed,
                model_hw=image_size,
                device=self.device,
                chunk_size=chunk_size,
                overlap=overlap,
                point_batch_size=point_batch_size,
                use_autocast=use_autocast
            )
            
            print(f"Tracked window: [{start_idx}, {end_idx-1}] (length={end_idx-start_idx})")
            print(f"Tracks shape: {tracks.shape}, Visible shape: {visible.shape}")

            # ---- Cluster high-motion (k=2) + 20% height threshold ----
            high_idx, k2_labels, k2_centers, motion_used, pix_thresh = self.tap_utils.cluster_high_motion_indices_k2(
                tracks=tracks, visible=visible, image_height=H, min_frac_height=0.20
            )
            print(f"k-means centers (low, high): {k2_centers} | threshold: {pix_thresh:.1f}px | selected: {len(high_idx)} points")


            # ---- Format results ----
            # Only save tracks for high-motion points
            high_motion_tracks = tracks[high_idx]  # Shape: (N_high, T, 2)
            high_motion_visible = visible[high_idx]  # Shape: (N_high, T)
            
            # Return multi-point format directly (reversed to forward time order)
            if len(high_idx) > 0:
                print(f"[DEBUG] Returning {len(high_idx)} high-motion points for streak {start_idx}-{end_idx}")
                print(f"[DEBUG] high_motion_tracks shape: {high_motion_tracks.shape}")
                print(f"[DEBUG] high_motion_visible shape: {high_motion_visible.shape}")
                
                # Reverse the time dimension to get forward time order
                return {
                    "pred_tracks": high_motion_tracks[:, ::-1, :],    # (N_high, T, 2) - reversed to forward time
                    "pred_visible": high_motion_visible[:, ::-1]      # (N_high, T) - reversed to forward time
                }
            else:
                # Fallback if no high-motion points found - return single point with zeros
                print(f"[DEBUG] No high-motion points found, returning zero tracks")
                return {
                    "pred_tracks": np.zeros((1, T, 2), dtype=np.float32),
                    "pred_visible": np.zeros((1, T), dtype=bool)
                }


# ------------------------------- SAM Server -----------------------------------
class SAMInferenceServer(InferenceServer):
    def __init__(
        self,
        model_cfg: str,
        checkpoint_path: str,
        output_folder: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.device = device
        self.predictor = build_sam2_video_predictor(model_cfg, checkpoint_path, device=self.device)
        self.output_folder = output_folder
        os.makedirs(output_folder, exist_ok=True)
        self.utils = Utils()

    def run_model(
        self,
        segment: np.ndarray,
        pixel_locations: Optional[List[Tuple[int, int]]] = None,
        gripper_widths: Optional[List[float]] = None,
        disable_tracking: Optional[bool] = False,
        supervision: Optional[str] = "pick_supervision"
    ) -> Dict[str, np.ndarray]:
        assert pixel_locations is not None, "Pixel location is required for SAM"

        with tempfile.TemporaryDirectory() as tmp_dir:
            video_path = os.path.join(tmp_dir, "video.mp4")
            self.utils.save_video_array_to_tmp(segment, video_path)

            inference_state = self.predictor.init_state(video_path=video_path)
            self.predictor.reset_state(inference_state)

            points = np.array([pixel_locations], dtype=np.float32)
            labels = np.array([1], dtype=np.int32)
            self.predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=1,
                points=points,
                labels=labels,
            )

            mask_dict = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(inference_state):
                for i, obj_id in enumerate(out_obj_ids):
                    mask = (out_mask_logits[i] > 0.0).cpu().numpy()
                    mask_dict[out_frame_idx] = mask

            T = segment.shape[0]
            H, W = segment.shape[1], segment.shape[2]
            mask_array = np.zeros((T, H, W, 1), dtype=bool)
            for t, mask in mask_dict.items():
                mask_array[t, :, :, 0] = mask

            return {"masks": mask_array}


# ------------------------------------ Main ------------------------------------
def process_demonstration(video_path: str, gripper_closed_frames_file: str, gripper_widths_pkl_path: str, output_dir: str = "."):
    """Process a single demonstration with given paths."""
    inference_server = TAPNextInferenceServer(chunk_size=170, overlap=5)
    utils = Utils()
    visualizer = TapVisualizer()

    processed_streaks: Dict[int, str] = {}

    # Load video once (used later for padding/visualization)
    video = utils.load_data(video_path)

    # Create streaks (adjust paths as needed)
    streak_finder = StreakFinder(
        video_path=video_path,
        gripper_closed_frames_file=gripper_closed_frames_file,
        gripper_widths_pkl_path=gripper_widths_pkl_path,
    )
    streaks = streak_finder.create_streaks()

    for streak in streaks:
        out_path = inference_server(streak, disable_tracking=(False, False))
        processed_streaks[streak.start_idx] = out_path

    # Combine per-streak outputs in time
    print(f"[DEBUG] Processing {len(processed_streaks)} primitive-separated streaks...")
    
    # Collect all primitive-separated zarr data
    all_primitive_data = []
    for streak_start, streak_path in processed_streaks.items():
        print(f"[DEBUG] Streak {streak_start}: {streak_path}")
        # Check what's in each streak zarr
        streak_zarr = zarr.open(streak_path, mode="r")
        print(f"[DEBUG]   binary_masks shape: {streak_zarr['binary_masks'].shape}")
        print(f"[DEBUG]   attrs: {dict(streak_zarr.attrs)}")
        all_primitive_data.append(streak_zarr['binary_masks'][:])
    
    # Stitch all primitive-separated data at correct temporal positions
    if all_primitive_data:
        # Get reference shape from first streak
        reference_shape = all_primitive_data[0].shape[1:]  # (H, W, channels)
        H, W, channels = reference_shape
        T_total = video.shape[0]  # Full video length
        
        # Ensure all arrays have the same shape except for time dimension
        for i, data in enumerate(all_primitive_data):
            if data.shape[1:] != reference_shape:
                print(f"[WARNING] Streak {i} has different shape {data.shape} vs reference {reference_shape}")
        
        # Create final zarr with full video length
        final_result_path = os.path.join(output_dir, "right_keypoint.zarr")
        if os.path.exists(final_result_path):
            shutil.rmtree(final_result_path)
        
        root = zarr.open(final_result_path, mode='w')
        zarr_dataset = root.create_dataset(
            'binary_masks',
            shape=(T_total, H, W, channels),
            chunks=(1, H, W, channels),
            compressor=numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.BITSHUFFLE),
            dtype=np.uint8
        )
        
        # Stitch each streak at its correct temporal position
        streak_starts = sorted(processed_streaks.keys())
        for i, (streak_start, streak_path) in enumerate(processed_streaks.items()):
            streak_data = all_primitive_data[i]
            T_streak = streak_data.shape[0]
            
            print(f"[DEBUG] Stitching streak {streak_start}: frames {streak_start}-{streak_start + T_streak - 1}")
            
            # Place streak data at correct temporal position
            for t in range(T_streak):
                global_t = streak_start + t
                if global_t < T_total:  # Ensure we don't exceed video length
                    zarr_dataset[global_t] = streak_data[t]
        
        # Add metadata
        root.attrs.update({
            'shape': (T_total, H, W, channels),
            'pick_channel': 0,
            'place_channel': 1,
            'total_frames': T_total,
            'num_streaks': len(processed_streaks),
            'frame_shape': (H, W)
        })
        
        print(f"[DEBUG] Saved primitive-separated zarr with shape ({T_total}, {H}, {W}, {channels})")
        print(f"[DEBUG]   Pick channel: 0")
        print(f"[DEBUG]   Place channel: 1")
        print(f"[DEBUG]   Total frames: {T_total}")
        print(f"[DEBUG]   Number of streaks: {len(processed_streaks)}")
        
        # Create primitive-separated visualization videos
        print(f"[DEBUG] Creating primitive-separated visualization videos...")
        from visualizer import SAMVisualizer
        
        # Create visualizer for primitive visualization
        primitive_visualizer = SAMVisualizer(
            output_folder=output_dir,
            demo_name="primitive_visualization",
            demo_data_path=video_path  # Use the original video for overlay
        )
        
        # Create pick and place channel videos
        primitive_result = primitive_visualizer.visualize_primitive(
            zarr_path=final_result_path,
            output_dir=output_dir,
            fps=60,
            point_radius=7,
            overlay_original=True
        )
        
        print(f"[DEBUG] ✅ Primitive visualization videos created:")
        print(f"  Pick channel video: {primitive_result['pick_video']}")
        print(f"  Place channel video: {primitive_result['place_video']}")
    
    # Clean up temporary zarr files from processed streaks
    for streak_start, streak_path in processed_streaks.items():
        if os.path.exists(streak_path):
            shutil.rmtree(streak_path)
            print(f"[DEBUG] Deleted temporary streak zarr: {streak_path}")

def main():
    """Default main function for backward compatibility."""
    process_demonstration(
        video_path="/local/real/jgoler/right_rgb.mp4",
        gripper_closed_frames_file="/local/real/jgoler/gripper_closed_frames.txt",
        gripper_widths_pkl_path="/local/real/jgoler/gripper_widths.pkl",
        output_dir="."
    )

if __name__ == "__main__":
    main()
