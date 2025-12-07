import os
import cv2
import torch
import numpy as np
from typing import Tuple, Optional
import zarr
import shutil
import numcodecs

from utils import Utils
from tap_utils import TAPUtils
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
from tapnet.tapnext.tapnext_torch import TAPNext


# ==============================
# ROI utils
# ==============================
def make_roi_box(H: int, W: int, left_x: int, upper_y: int, right_x: int, lower_y: int) -> Tuple[int, int, int, int]:
    """Clamp and return a valid (lx, uy, rx, ly) ROI box within the frame."""
    lx = max(0, min(W - 1, int(left_x)))
    rx = max(0, min(W - 1, int(right_x)))
    uy = max(0, min(H - 1, int(upper_y)))
    ly = max(0, min(H - 1, int(lower_y)))
    if rx < lx: lx, rx = rx, lx
    if ly < uy: uy, ly = ly, uy
    return lx, uy, rx, ly


def generate_grid_points_in_box(lx: int, uy: int, rx: int, ly: int, rows: int, cols: int) -> np.ndarray:
    """Generate (x,y) grid points strictly inside the ROI box (inclusive)."""
    w = max(1, rx - lx + 1)
    h = max(1, ly - uy + 1)
    xs = (np.arange(cols) + 0.5) * (w / cols) + lx
    ys = (np.arange(rows) + 0.5) * (h / rows) + uy
    xv, yv = np.meshgrid(xs, ys)
    return np.stack([xv.ravel(), yv.ravel()], axis=-1).astype(np.float32)


def draw_box(frame_bgr: np.ndarray, box: Tuple[int, int, int, int], color=(0, 0, 255), thickness=2):
    lx, uy, rx, ly = box
    cv2.rectangle(frame_bgr, (lx, uy), (rx, ly), color, thickness)


def get_video_fps(path: str, fallback: float = 30.0) -> float:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return fallback
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else fallback


# ==============================
# Chunked multipoint tracker on a reversed clip (seed frame first)
# ==============================
def track_points_backwards_chunked_multipoint(
    model,
    video_rev: np.ndarray,           # [K,H,W,3] reversed clip; seed frame is index 0
    points_seed: np.ndarray,         # [N,2] points at seed frame (original pixels)
    model_hw: Tuple[int, int] = (256, 256),
    device: str = "cuda",
    chunk_size: int = 24,
    overlap: int = 5,
    point_batch_size: int = 16,
    use_autocast: bool = True,
):
    """Stream TAPNext across a reversed clip, reseeding points per chunk at local t=0."""
    import contextlib
    T, H, W, _ = video_rev.shape
    mh, mw = model_hw
    N = len(points_seed)

    utils = Utils()
    vid_resized = utils.resize_video_array(video_rev, mh)  # [T,mh,mw,3]
    if vid_resized.shape[0] != T:
        raise ValueError(f"resize_video_array returned wrong T: {vid_resized.shape}")

    tracks_out = np.full((N, T, 2), np.nan, dtype=np.float32)
    visible_out = np.zeros((N, T), dtype=np.uint8)

    next_seed_xy = points_seed.astype(np.float32).copy()
    next_seed_local = 0
    start = 0
    tapu = TAPUtils()

    # perf knobs
    torch.backends.cuda.matmul.allow_tf32 = True

    def maybe_autocast():
        if not use_autocast:
            return contextlib.nullcontext()
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            return torch.autocast(device_type="cuda", dtype=torch.float16)

    def to_BL(arr: np.ndarray, B: int, L: int) -> np.ndarray:
        """Normalize [L,B,...] or [B,L,...] to [B,L,...]."""
        if arr.shape[0] == L and arr.shape[1] == B:
            return np.transpose(arr, (1, 0) + tuple(range(2, arr.ndim)))
        if arr.shape[0] == B and arr.shape[1] == L:
            return arr
        raise ValueError(f"Unexpected shape {arr.shape}, expected (B,L,*) or (L,B,*) with B={B}, L={L}")

    while start < T:
        end = min(start + chunk_size, T)
        L = end - start
        chunk = vid_resized[start:end]
        video_t = torch.from_numpy(chunk).float().div(255.0).unsqueeze(0).to(device, non_blocking=True)

        for s in range(0, N, point_batch_size):
            e = min(s + point_batch_size, N)
            seeds_batch = next_seed_xy[s:e]

            qpts_np = tapu.make_query_points_from_xy(
                seeds_batch, keypoint_frame_idx=next_seed_local, orig_hw=(H, W), model_hw=(mh, mw)
            )
            query_points = torch.from_numpy(qpts_np)[None].to(device, non_blocking=True)

            pt_list, vis_list = [], []
            with torch.inference_mode():
                with maybe_autocast():
                    pred_tracks, _, visible_logits, state = model(video=video_t[:, :1], query_points=query_points)
                pt_list.append(pred_tracks.detach().cpu())
                vis_list.append((visible_logits > 0).detach().cpu())
                for t_local in range(1, L):
                    with maybe_autocast():
                        curr_tracks, _, curr_vis_logits, state = model(video=video_t[:, t_local:t_local+1], state=state)
                    pt_list.append(curr_tracks.detach().cpu())
                    vis_list.append((curr_vis_logits > 0).detach().cpu())

            tracks_t = torch.cat(pt_list, dim=1).transpose(1, 2).squeeze(0).numpy()                    # [L,B,2] or [B,L,2] (y,x)
            visible_t = torch.cat(vis_list, dim=1).transpose(1, 2).squeeze(0).numpy().astype(np.uint8) # [L,B,1] or [B,L,1]

            tr_xy_model = tracks_t[..., [1, 0]]  # (x,y) in model space
            tr_xy = tr_xy_model.copy()
            tr_xy[..., 0] *= (W / float(mw if mw else 1))
            tr_xy[..., 1] *= (H / float(mh if mh else 1))

            B = e - s
            tr_xy_BL = to_BL(tr_xy, B=B, L=L)                    # [B,L,2]
            vis_BL   = to_BL(visible_t.squeeze(-1), B=B, L=L)    # [B,L]

            tracks_out[s:e, start:end]  = tr_xy_BL
            visible_out[s:e, start:end] = vis_BL

            del query_points, pt_list, vis_list, state
            torch.cuda.empty_cache()

        if end >= T:
            del video_t
            torch.cuda.empty_cache()
            break

        # pick next chunk start (anchor on any visible)
        ovl_lo = max(start, end - overlap)
        next_start = None
        for t_global in range(end - 1, ovl_lo - 1, -1):
            if np.any(visible_out[:, t_global] == 1):
                next_start = t_global
                break
        if next_start is None:
            for t_global in range(end - 1, start - 1, -1):
                if np.any(visible_out[:, t_global] == 1):
                    if t_global > start:
                        next_start = t_global
                    break
        if next_start is None:
            next_start = end - overlap if overlap > 0 else end
        if next_start <= start:
            candidate = end - overlap if overlap > 0 else end
            next_start = candidate if candidate > start else end

        # reseed per point for next chunk
        for i in range(N):
            seed_set = False
            for t_global in range(end - 1, ovl_lo - 1, -1):
                if visible_out[i, t_global] == 1:
                    next_seed_xy[i] = tracks_out[i, t_global]; seed_set = True; break
            if not seed_set:
                for t_global in range(end - 1, start - 1, -1):
                    if visible_out[i, t_global] == 1:
                        next_seed_xy[i] = tracks_out[i, t_global]; seed_set = True; break

        next_seed_local = 0
        start = next_start

        del video_t
        torch.cuda.empty_cache()

    return tracks_out, visible_out


# ==============================
# K=2 clustering + 20% height threshold
# ==============================
def _kmeans_1d_k2(values: np.ndarray, max_iters: int = 100):
    """Simple 1-D k-means with k=2."""
    v = np.asarray(values, dtype=np.float32).reshape(-1)
    n = len(v)
    if n == 0:
        return np.array([], dtype=int), np.array([0.0, 0.0], dtype=np.float32)
    c0, c1 = np.percentile(v, [25, 75]).astype(np.float32)
    if c0 == c1:
        labels = (v > c0).astype(int)
        return labels, np.array([c0, c1], dtype=np.float32)
    labels = np.zeros(n, dtype=int)
    for _ in range(max_iters):
        d0 = np.abs(v - c0); d1 = np.abs(v - c1)
        new_labels = (d1 < d0).astype(int)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if np.any(labels == 0): c0 = float(v[labels == 0].mean())
        if np.any(labels == 1): c1 = float(v[labels == 1].mean())
    centers = np.array([c0, c1], dtype=np.float32)
    order = np.argsort(centers)
    centers = centers[order]
    if order[0] == 1:  # ensure label 1 is the higher-motion cluster
        labels = 1 - labels
    return labels, centers


def cluster_high_motion_indices_k2(
    tracks: np.ndarray,
    visible: np.ndarray,
    image_height: int,
    min_frac_height: float = 0.20,
):
    """
    1) Per-point displacement between first & last *visible* positions.
    2) K-means (k=2) on that 1D motion.
    3) Keep only the high-motion cluster with motion >= min_frac_height * image_height.
    """
    N, K, _ = tracks.shape
    motion = np.zeros(N, dtype=np.float32)
    for i in range(N):
        vis = np.where(visible[i] > 0)[0]
        if len(vis) >= 2:
            p0 = tracks[i, vis[0]]
            p1 = tracks[i, vis[-1]]
            motion[i] = np.linalg.norm(p1 - p0)
        else:
            motion[i] = 0.0

    labels, centers = _kmeans_1d_k2(motion, max_iters=100)
    high_idx = np.where(labels == 1)[0]

    # absolute pixel threshold (e.g., 20% of image height)
    thresh_px = float(min_frac_height) * float(image_height)
    high_idx = high_idx[motion[high_idx] >= thresh_px]

    # fallback: if all filtered out, keep the max-motion point
    if high_idx.size == 0 and N > 0:
        high_idx = np.array([int(np.argmax(motion))], dtype=int)

    return high_idx, labels, centers, motion, thresh_px


# ==============================
# Visualization: POINTS ONLY (no tracks), with HUD
# ==============================
def create_visualization_points_only(
    video_array,
    tracks,
    visible,
    high_motion_indices,
    start_idx,
    end_idx,
    box: Tuple[int, int, int, int],
    output_path="./motion_analysis_points_only.mp4",
    fps=30,
    *,
    chunk_size: int,          # SAME chunk_size used for tracking
    point_batch_size: int,    # SAME point_batch_size used for tracking
    point_radius: int = 6,
    only_high: bool = True,   # draw only the high-motion cluster
):
    """
    Render full video with ROI box; overlay ONLY point markers (no tracks, no trails).
    Overlays are shown only in the tracked window [start_idx, end_idx).
    """
    T, H, W, _ = video_array.shape
    N, K, _ = tracks.shape

    # Colors (BGR)
    COLOR_HIGH = (0, 0, 255)  # red
    BOX_COLOR  = (0, 0, 255)
    WHITE      = (255, 255, 255)
    GREY       = (120, 120, 120)

    # HUD counts
    num_chunks = (K + chunk_size - 1) // chunk_size
    num_point_batches = (N + point_batch_size - 1) // point_batch_size

    # Which indices to draw
    hi = np.asarray(high_motion_indices, dtype=int)
    hi = hi[(hi >= 0) & (hi < N)]
    draw_indices = hi if (only_high and hi.size > 0) else np.arange(N, dtype=int)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    for t in range(T):
        frame = cv2.cvtColor(video_array[t], cv2.COLOR_RGB2BGR)

        # draw ROI box on every frame
        lx, uy, rx, ly = box
        cv2.rectangle(frame, (lx, uy), (rx, ly), BOX_COLOR, 2)

        in_tracked = (start_idx <= t < end_idx)
        if in_tracked:
            k = end_idx - 1 - t  # seed frame -> k=0
            batch_idx = k // chunk_size
            batch_text = f"Batch {batch_idx+1}/{num_chunks}"

            # POINTS ONLY (no lines anywhere)
            if draw_indices.size == 0:
                cv2.putText(frame, "No high-motion points passed threshold",
                            (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)
            else:
                for i in draw_indices:
                    if visible[i, k] == 0:
                        continue
                    x, y = tracks[i, k]
                    if np.isnan(x) or np.isnan(y):
                        continue
                    px, py = int(round(x)), int(round(y))
                    if not (0 <= px < W and 0 <= py < H):
                        continue
                    cv2.circle(frame, (px, py), int(point_radius), COLOR_HIGH, -1)

            # HUD (tracked)
            cv2.putText(frame, f"Frame {t}/{T-1}    {batch_text}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 2, WHITE, 2)
            cv2.putText(frame, f"Tracked [{start_idx}:{end_idx-1}]   Mode=POINTS ONLY   Showing HIGH-MOTION ONLY: {draw_indices.size} pts   Pt batches {num_point_batches} (size={point_batch_size})",
                        (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
        else:
            # HUD (untracked)
            cv2.putText(frame, f"Frame {t}/{T-1}    Batch -/-",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREY, 2)
            cv2.putText(frame, f"Untracked region",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)

        writer.write(frame)

    writer.release()


# ==============================
# Multi-point tracking video creation
# ==============================
def create_multi_point_tracking_video(
    video_array: np.ndarray,
    pred_tracks: np.ndarray,
    pred_visible: np.ndarray,
    high_motion_indices: np.ndarray,
    output_path: str = "./multi_point_tracking.mp4",
    fps: int = 30,
    point_radius: int = 6,
    only_high_motion: bool = True
):
    """
    Create a tracking video for multiple points from zarr data.
    
    Args:
        video_array: Original video array (T, H, W, 3)
        pred_tracks: Tracking data from zarr (N, T, 2) - (x, y) coordinates
        pred_visible: Visibility data from zarr (N, T) - boolean visibility
        high_motion_indices: Indices of high-motion points to highlight
        output_path: Output video path
        fps: Video FPS
        point_radius: Radius of tracking points
        only_high_motion: If True, only show high-motion points
    """
    T, H, W, _ = video_array.shape
    N = pred_tracks.shape[0]
    
    # Convert zarr arrays to numpy if needed
    if hasattr(pred_tracks, '__getitem__') and hasattr(pred_tracks, 'shape'):
        tracks_np = pred_tracks[:]  # Load from zarr
    else:
        tracks_np = pred_tracks
    
    if hasattr(pred_visible, '__getitem__') and hasattr(pred_visible, 'shape'):
        visible_np = pred_visible[:]  # Load from zarr
    else:
        visible_np = pred_visible
    
    # Ensure shapes are correct
    if tracks_np.ndim != 3 or tracks_np.shape != (N, T, 2):
        raise ValueError(f"Expected tracks shape (N, T, 2), got {tracks_np.shape}")
    if visible_np.ndim != 2 or visible_np.shape != (N, T):
        raise ValueError(f"Expected visible shape (N, T), got {visible_np.shape}")
    
    # Determine which points to show
    if only_high_motion and high_motion_indices is not None:
        show_indices = high_motion_indices
        print(f"Showing {len(show_indices)} high-motion points out of {N} total points")
    else:
        show_indices = np.arange(N)
        print(f"Showing all {N} points")
    
    # Colors (BGR format for OpenCV)
    COLOR_HIGH_MOTION = (0, 0, 255)      # Red for high-motion points
    COLOR_OTHER = (0, 255, 0)            # Green for other points
    COLOR_BORDER = (255, 255, 255)       # White border
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
    
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer at {output_path}")
    
    print(f"Creating tracking video with {len(show_indices)} points over {T} frames...")
    
    for frame_idx in range(T):
        # Get the current frame
        frame = video_array[frame_idx].copy()
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # Draw tracking points for this frame
        for point_idx in show_indices:
            if point_idx >= N:
                continue
                
            # Check if point is visible in this frame
            if frame_idx < visible_np.shape[1] and visible_np[point_idx, frame_idx]:
                # Get coordinates
                x, y = tracks_np[point_idx, frame_idx]
                
                # Skip if coordinates are NaN or invalid
                if np.isnan(x) or np.isnan(y):
                    continue
                
                # Convert to integers and clamp to frame bounds
                px, py = int(round(x)), int(round(y))
                px = max(0, min(px, W - 1))
                py = max(0, min(py, H - 1))
                
                # Choose color based on whether this is a high-motion point
                if point_idx in high_motion_indices:
                    color = COLOR_HIGH_MOTION
                else:
                    color = COLOR_OTHER
                
                # Draw the point with border
                cv2.circle(frame_bgr, (px, py), point_radius, color, -1)
                cv2.circle(frame_bgr, (px, py), point_radius + 2, COLOR_BORDER, 2)
        
        # Write the frame
        writer.write(frame_bgr)
    
    writer.release()
    print(f"Multi-point tracking video saved to: {output_path}")
    return output_path


# ==============================
# Main
# ==============================
def main():
    utils = Utils()

    # ---- Paths / model ----
    video_path = "/local/real/jgoler/right_rgb.mp4"
    ckpt_path = "./checkpoints/bootstapnext_ckpt.npz"
    device = "cuda"
    image_size = (256, 256)

    # ---- Seed frame & window length ----
    seed_frame_idx = 320           # seed at this original frame
    num_backward_frames = 140      # track this many frames back from seed

    # ---- ROI & seeding ----
    grid_rows, grid_cols = 10, 10    # number of seed points inside the box

    # ---- Load video ----
    video_array = utils.load_video(path=video_path)
    if video_array is None:
        print("Failed to load video.")
        return
    T, H, W, _ = video_array.shape
    seed_frame_idx = min(max(0, seed_frame_idx), T - 1)

    # match source fps for output
    src_fps = get_video_fps(video_path, fallback=30.0)

    # compute ROI box: width 25–75%, height 60–100%
    lower_y = H
    upper_y = int(0.6 * H)
    left_x  = int(0.25 * W)
    right_x = int(0.75 * W)
    box = make_roi_box(H, W, left_x, upper_y, right_x, lower_y)

    # seed points only inside ROI
    points_seed = generate_grid_points_in_box(*box, rows=grid_rows, cols=grid_cols)
    print(f"Seeding {len(points_seed)} points inside box {box}")

    # ---- Load TAPNext ----
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        return
    model = TAPNext(image_size=image_size)
    model = restore_model_from_jax_checkpoint(model, ckpt_path)
    model = model.to(device).eval()

    # ---- Tracking ----
    chunk_size = 500
    overlap = 5
    point_batch_size = 64
    use_autocast = True

    # Slice video to get window around seed frame and reverse so seed is at index 0
    start_idx = max(0, seed_frame_idx - num_backward_frames + 1)
    end_idx = seed_frame_idx + 1
    sub_video = video_array[start_idx:end_idx]     # [K,H,W,3]
    video_rev = sub_video[::-1]                   # reversed: seed frame is index 0
    
    (tracks, visible) = track_points_backwards_chunked_multipoint(
        model=model,
        video_rev=video_rev,
        points_seed=points_seed,
        model_hw=image_size,
        device=device,
        chunk_size=chunk_size,
        overlap=overlap,
        point_batch_size=point_batch_size,
        use_autocast=use_autocast,
    )
    print(f"Tracked window: [{start_idx}, {end_idx-1}] (length={end_idx-start_idx})")
    print(f"Tracks shape: {tracks.shape}, Visible shape: {visible.shape}")

    # ---- Cluster high-motion (k=2) + 20% height threshold ----
    high_idx, k2_labels, k2_centers, motion_used, pix_thresh = cluster_high_motion_indices_k2(
        tracks=tracks, visible=visible, image_height=H, min_frac_height=0.20
    )
    print(f"k-means centers (low, high): {k2_centers} | threshold: {pix_thresh:.1f}px | selected: {len(high_idx)} points")

    # ---- Save results ----
    # Create a dictionary with the tracking data (only numpy arrays)
    # Only save tracks for high-motion points
    high_motion_tracks = tracks[high_idx]  # Shape: (49, 140, 2) instead of (100, 140, 2)
    high_motion_visible = visible[high_idx]  # Shape: (49, 140) instead of (100, 140)
    
    tracking_data = {
        "pred_tracks": high_motion_tracks,
        "pred_visible": high_motion_visible,
        "high_motion_indices": high_idx,
        "motion_for_clustering": motion_used,
        "k2_labels": k2_labels,
        "k2_centers": k2_centers,
        "box": np.array(box),
        "points_seed": points_seed[high_idx]  # Only save seed points for high-motion points
    }
    
    # Save to zarr
    zarr_output_path = "./motion_analysis_tracks.zarr"
    utils.save_group_as_zarr(
        data_dict=tracking_data,
        output_path=zarr_output_path,
        overwrite=True
    )
    print(f"Saved tracking data to {zarr_output_path}")

    # ---- Render full video with ROI box + ONLY high-motion points + HUD ----
    out_path = "./motion_analysis_points_only.mp4"
    create_visualization_points_only(
        video_array=video_array,
        tracks=tracks,
        visible=visible,
        high_motion_indices=high_idx,
        start_idx=start_idx,
        end_idx=end_idx,
        box=box,
        output_path=out_path,
        fps=src_fps,
        chunk_size=chunk_size,
        point_batch_size=point_batch_size,
        point_radius=6,
        only_high=True,
    )
    print(f"Saved {out_path}")

    # ---- Pad zarr to full video length ----
    padded_zarr_path = "./motion_analysis_tracks_padded.zarr"
    
    # Custom padding for (N, T, 2) format - place tracked data in correct timeline position
    if os.path.exists(padded_zarr_path):
        shutil.rmtree(padded_zarr_path)
    
    root = zarr.open(padded_zarr_path, mode='w')
    
    # Pad pred_tracks: (N, T, 2) -> (N, total_frames, 2)
    tracks_array = high_motion_tracks  # Shape: (49, 140, 2) - only high-motion points
    N, T_tracked, _ = tracks_array.shape
    
    # Create padded array with zeros for all frames
    padded_tracks = np.zeros((N, T, 2), dtype=tracks_array.dtype)
    
    # Place tracked data in the correct timeline position
    # Tracked data covers frames [start_idx, end_idx-1] = [181, 319]
    # Since we passed reversed video to the tracking function:
    # - tracks[:, 0, :] corresponds to frame 320 (seed frame in reversed video)
    # - tracks[:, -1, :] corresponds to frame 181 (end of backward tracking in reversed video)
    # We need to reverse the result to get correct timeline order:
    # - Frame 320 should get the seed positions
    # - Frame 181 should get the final tracked positions
    
    # Fill the entire tracked window with the REVERSED tracking data
    padded_tracks[:, start_idx:end_idx, :] = high_motion_tracks[:, ::-1, :]  # Reverse the time dimension
    
    # Pad pred_visible: (N, T) -> (N, total_frames)
    visible_array = high_motion_visible  # Shape: (49, 140) - use the filtered visible array
    padded_visible = np.full((N, T), False, dtype=visible_array.dtype)
    
    # Fill the entire tracked window with REVERSED visibility data
    padded_visible[:, start_idx:end_idx] = visible_array[:, ::-1]  # Reverse the time dimension
    
    # Save padded arrays
    root.create_dataset('pred_tracks', data=padded_tracks, chunks=(1, 1, 2), 
                       compressor=numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.SHUFFLE))
    root.create_dataset('pred_visible', data=padded_visible, chunks=(1, 1), 
                       compressor=numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.SHUFFLE))
    
    print(f"Padded tracking data: frames 0-{start_idx-1} (empty), {start_idx}-{end_idx-1} (tracked), {end_idx}-{T-1} (empty)")
    print(f"Saved to {padded_zarr_path}")

    # ---- Create tracking video using visualizer ----
    from visualizer import TapVisualizer
    
    # Load the padded zarr data
    pred_tracks = zarr.open(padded_zarr_path, mode="r")["pred_tracks"]
    pred_visible = zarr.open(padded_zarr_path, mode="r")["pred_visible"]
    
    # Create a custom tracking video for multiple points
    tracking_video_path = "./motion_analysis_tracking_video.mp4"
    
    # Since we're now only working with high-motion points, indices are sequential
    high_motion_indices_for_viz = np.arange(len(high_idx))
    
    create_multi_point_tracking_video(
        video_array=video_array,
        pred_tracks=pred_tracks,
        pred_visible=pred_visible,
        high_motion_indices=high_motion_indices_for_viz,
        output_path=tracking_video_path,
        fps=src_fps
    )
    print(f"Created tracking video: {tracking_video_path}")

    # ---- Save additional metadata ----
    np.save("./motion_analysis_seed_box_cluster.npy", {
        "box": box,
        "points_seed": points_seed,
        "tracks": tracks,
        "visible": visible,
        "motion_for_clustering": motion_used,
        "k2_labels": k2_labels,
        "k2_centers": k2_centers,
        "high_motion_indices": high_idx,
        "seed_frame_idx": seed_frame_idx,
        "tracked_window": (start_idx, end_idx),
        "pixel_threshold": pix_thresh,
        "min_frac_height": 0.20,
        "chunk_size": chunk_size,
        "point_batch_size": point_batch_size,
        "zarr_path": zarr_output_path,
        "padded_zarr_path": padded_zarr_path,
        "tracking_video_path": tracking_video_path
    })
    print("Saved additional metadata to motion_analysis_seed_box_cluster.npy")


if __name__ == "__main__":
    main()
