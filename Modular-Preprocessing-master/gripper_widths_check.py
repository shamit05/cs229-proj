import os
import cv2
import pickle
import numpy as np
from typing import List, Union, Optional
from masks import Mask  # expects .create_gripper_mask(...)

def _read_widths_pkl_generic(pkl_path: str) -> np.ndarray:
    """
    Robust PKL reader:
      - supports a stream of many pickled items, or
      - a single pickled list/ndarray of floats.
    Returns a 1D float64 numpy array (may be length != T).
    """
    assert os.path.exists(pkl_path), f"PKL not found: {pkl_path}"
    objs: List[Union[float, list, np.ndarray]] = []
    with open(pkl_path, "rb") as f:
        while True:
            try:
                objs.append(pickle.load(f))
            except EOFError:
                break
    if not objs:
        raise ValueError(f"No objects in {pkl_path}")

    # If exactly one list/array → use it; else flatten everything
    if len(objs) == 1 and isinstance(objs[0], (list, tuple, np.ndarray)):
        base = np.asarray(objs[0], dtype=np.float64).ravel()
    else:
        flat = []
        for o in objs:
            if isinstance(o, (list, tuple, np.ndarray)):
                flat.extend(np.asarray(o, dtype=np.float64).ravel().tolist())
            else:
                flat.append(float(o))
        base = np.asarray(flat, dtype=np.float64).ravel()

    # Clean/sanitize
    base = np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)
    base = np.maximum(base, 0.0)
    return base


def _align_widths_to_T(widths: np.ndarray, T: int) -> np.ndarray:
    """
    Interpolates/repeats widths to be length T (float32).
    - If widths has length 1, repeat it T times.
    - If lengths match, return as-is.
    - Else, linear interpolation to length T.
    """
    if T <= 0:
        return np.zeros((0,), dtype=np.float32)

    if widths.size == 0:
        return np.zeros((T,), dtype=np.float32)

    if widths.size == 1:
        out = np.full((T,), float(widths[0]), dtype=np.float64)
    elif widths.size == T:
        out = widths.astype(np.float64, copy=False)
    else:
        L = widths.size
        x_old = np.linspace(0, T - 1, L, dtype=np.float64)
        x_new = np.arange(T, dtype=np.float64)
        out = np.interp(x_new, x_old, widths.astype(np.float64))
    return out.astype(np.float32)


def _centroid_from_mask(mask: np.ndarray) -> Optional[tuple]:
    """Return (x,y) centroid of positive pixels, or None if mask empty."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


def overlay_gripper_masks_on_video(
    video_path: str,
    widths_pkl_path: str,
    output_path: str,
    fully_open_width: float = 0.08656666,
    mask_width_scale: float = 0.7,
    extend_up_ratio: float = 0.05,
    alpha: float = 0.30,
    draw_centroid: bool = True,
    max_frames: Optional[int] = None,
) -> None:
    """
    Reads a video and a gripper-widths PKL, builds a per-frame mask using Mask.create_gripper_mask,
    overlays it on each frame, and writes a new MP4.

    Args:
        video_path: input video (e.g., .mp4)
        widths_pkl_path: PKL with per-frame widths (stream or single list/array supported)
        output_path: where to write the overlaid video
        fully_open_width: meters → px reference used by your mask geometry
        mask_width_scale: scales computed width (e.g., 0.7 narrows mask)
        extend_up_ratio: how much to lift the mask top relative to H (e.g., 0.05)
        alpha: overlay transparency in [0..1]
        draw_centroid: if True, draw a magenta crosshair at the mask centroid
        max_frames: optional cap for debugging

    Returns:
        None (writes output_path)
    """
    assert os.path.exists(video_path), f"Video not found: {video_path}"
    widths_raw = _read_widths_pkl_generic(widths_pkl_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    # Meta
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None

    # Decide T (prefer metadata; fallback to max_frames if smaller)
    if max_frames is not None:
        T_target = max_frames
    else:
        T_target = total_frames_meta if total_frames_meta is not None and total_frames_meta > 0 else None

    # If metadata is unreliable, we can count frames — but that reads file twice.
    # Here we trust metadata when available; otherwise we’ll grow a list (rare).
    frames: List[np.ndarray] = []
    t = 0
    if T_target is None:
        # No reliable frame count → load frames (OK if video is not huge; otherwise add a fast-pass to count).
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
            t += 1
            if max_frames is not None and t >= max_frames:
                break
        cap.release()
        if len(frames) == 0:
            raise ValueError("No frames read from video.")

        T = len(frames)
        widths_T = _align_widths_to_T(widths_raw, T)

        # Writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

        mask_maker = Mask()
        for i in range(T):
            frame_bgr = frames[i]
            gw = float(widths_T[i])

            mask = mask_maker.create_gripper_mask(
                gripper_width_m=gw,
                fully_open_width=fully_open_width,
                H=H,
                W=W,
                extend_up_ratio=extend_up_ratio,
                mask_width_scale=mask_width_scale,
            ).astype(np.uint8)

            # colorize & overlay
            overlay = np.zeros_like(frame_bgr)
            overlay[mask > 0] = (0, 0, 255)  # red
            blended = cv2.addWeighted(overlay, float(alpha), frame_bgr, 1.0 - float(alpha), 0)

            # centroid (optional)
            if draw_centroid:
                c = _centroid_from_mask(mask)
                if c is not None:
                    cx, cy = int(round(c[0])), int(round(c[1]))
                    cv2.drawMarker(blended, (cx, cy), (255, 0, 255),
                                   markerType=cv2.MARKER_TILTED_CROSS,
                                   markerSize=16, thickness=2, line_type=cv2.LINE_AA)

            out.write(blended)

        out.release()
        print(f"[mask overlay] wrote {output_path}")
        return

    # Fast path: we know T from metadata
    T = T_target
    if max_frames is not None:
        T = min(T, max_frames)

    widths_T = _align_widths_to_T(widths_raw, T)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
    mask_maker = Mask()

    i = 0
    while i < T:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        gw = float(widths_T[i])
        mask = mask_maker.create_gripper_mask(
            gripper_width_m=gw,
            fully_open_width=fully_open_width,
            H=H,
            W=W,
            extend_up_ratio=extend_up_ratio,
            mask_width_scale=mask_width_scale,
        ).astype(np.uint8)

        overlay = np.zeros_like(frame_bgr)
        overlay[mask > 0] = (0, 0, 255)  # red
        blended = cv2.addWeighted(overlay, float(alpha), frame_bgr, 1.0 - float(alpha), 0)

        if draw_centroid:
            c = _centroid_from_mask(mask)
            if c is not None:
                cx, cy = int(round(c[0])), int(round(c[1]))
                cv2.drawMarker(blended, (cx, cy), (255, 0, 255),
                               markerType=cv2.MARKER_TILTED_CROSS,
                               markerSize=16, thickness=2, line_type=cv2.LINE_AA)

        out.write(blended)
        i += 1

    cap.release()
    out.release()
    print(f"[mask overlay] wrote {output_path}")


overlay_gripper_masks_on_video(
    video_path="/local/real/jgoler/right_rgb.mp4",
    widths_pkl_path="/local/real/jgoler/gripper_widths.pkl",
    output_path="with_masks.mp4",
    fully_open_width=0.08656666,
    mask_width_scale=0.7,
    extend_up_ratio=0.05,
    alpha=0.3,
    draw_centroid=True,
)
