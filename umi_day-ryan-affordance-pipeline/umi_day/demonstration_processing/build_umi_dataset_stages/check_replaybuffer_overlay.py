#!/usr/bin/env python3
"""
Overlay camera0_main_mask or camera0_main_keypoint on camera0_main_rgb and save/play the result.
Optionally export each raw RGB frame, mask, or keypoint as PNG files.

Examples
--------
# Mask overlay
python check_replaybuffer_overlay.py \
    --replay /home/ryanzhang/projects/data/2025-05-09/2025-05-09-jack-test00/replay_buffer_2025-05-09-jack-test00.zarr.zip \
    --out    mask_overlay.mp4 \
    --rgb-dir  rgb_frames \
    --mask-dir mask_frames

# Keypoint overlay (green)
python check_replaybuffer_overlay.py \
    --replay /home/ryanzhang/projects/data/2025-05-09/2025-05-09-jack-test00/replay_buffer_2025-05-09-jack-test00.zarr.zip \
    --out    keypoint_overlay.mp4 \
    --overlay-type keypoint \
    --rgb-dir  rgb_frames \
    --keypoint-dir keypoint_frames
"""

import argparse, cv2, numpy as np, zarr
from pathlib import Path

# ------------------------------------------------------------------  codecs
from umi_day.common import import_umi_source    # noqa: F401
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
register_codecs()
# ------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--replay", required=True,
                   help="Path to replay_buffer_*.zarr[.zip]")
    p.add_argument("--out", help="Output MP4 (omit for live window)")
    p.add_argument("--alpha", type=float, default=0.35,
                   help="Mask/keypoint transparency (default 0.35)")
    p.add_argument("--overlay-type", choices=['mask', 'keypoint'], default='mask',
                   help="What to overlay: mask or keypoint")
    p.add_argument("--rgb-dir",  type=Path,
                   help="Export every RGB frame as PNG to this directory")
    p.add_argument("--mask-dir", type=Path,
                   help="Export every MASK frame as PNG to this directory")
    p.add_argument("--keypoint-dir", type=Path,
                   help="Export every KEYPOINT frame as PNG to this directory")
    return p.parse_args()


def open_replay(path: Path):
    if path.suffix == ".zip":
        store = zarr.ZipStore(str(path), mode="r")
    else:
        store = str(path)
    return zarr.open(store, mode="r")


def maybe_prepare_dir(dir_path: Path):
    if dir_path is None:
        return
    dir_path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()

    rb_path = Path(args.replay).expanduser().resolve()
    assert rb_path.exists(), f"Replay buffer not found: {rb_path}"
    rb = open_replay(rb_path)

    rgb = rb["data"]["camera0_main_rgb"]  # (T,H,W,3) uint8
    
    if args.overlay_type == 'mask':
        overlay = rb["data"]["camera0_main_mask"][:]  # (T,H,W,1) uint8 → ndarray
        overlay = overlay.squeeze(-1)  # (T,H,W)
        overlay_name = "mask"
    else:  # keypoint
        overlay = rb["data"]["camera0_main_keypoint"][:]  # (T,H,W,3) uint8 → ndarray
        overlay_name = "keypoint"

    T, H, W, _ = rgb.shape
    print(f"Loaded {T} frames ({W}×{H})  overlay_type={args.overlay_type}  alpha={args.alpha}")

    # prepare optional export directories
    maybe_prepare_dir(args.rgb_dir)
    maybe_prepare_dir(args.mask_dir)
    maybe_prepare_dir(args.keypoint_dir)

    # video writer (if requested)
    writer = None
    if args.out:
        fourcc = cv2.VideoWriter_fourcc(*"avc1")   # H.264
        writer = cv2.VideoWriter(str(args.out), fourcc, 30, (W, H))
        if not writer.isOpened():
            raise RuntimeError("Could not open video writer")

    # loop through frames
    for i in range(T):
        frame = rgb[i].astype(np.float32)          # copy -> float32
        
        if args.overlay_type == 'mask':
            m = overlay[i] > 0                        # boolean mask
            if m.any():                                # blend only where mask > 0
                a = args.alpha
                frame[m, 1] = (1 - a) * frame[m, 1] + a * 255.0   # green overlay
        else:  # keypoint
            # Use keypoint data directly - keypoint is already RGB visualization
            kp_frame = overlay[i].astype(np.float32)
            # Apply alpha blending for keypoint overlay (green tint)
            a = args.alpha
            frame = (1 - a) * frame + a * kp_frame

        frame_u8 = frame.astype(np.uint8)          # back to uint8

        # ----- save raw RGB / overlay if requested -------------------------
        if args.rgb_dir is not None:
            cv2.imwrite(str(args.rgb_dir / f"rgb_{i:05d}.png"),
                        cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR))
        if args.mask_dir is not None and args.overlay_type == 'mask':
            cv2.imwrite(str(args.mask_dir / f"mask_{i:05d}.png"),
                        (overlay[i] * 255).astype(np.uint8))
        if args.keypoint_dir is not None and args.overlay_type == 'keypoint':
            cv2.imwrite(str(args.keypoint_dir / f"keypoint_{i:05d}.png"),
                        cv2.cvtColor(overlay[i], cv2.COLOR_RGB2BGR))

        # ----- either write to video or show live -----------------------
        if writer is not None:
            writer.write(cv2.cvtColor(frame_u8, cv2.COLOR_RGB2BGR))
        else:
            cv2.imshow("mask overlay  (ESC to quit)", frame_u8[..., ::-1])
            if cv2.waitKey(1) == 27:      # ESC
                break

    # cleanup
    if writer is not None:
        writer.release()
        print(f"Saved video → {args.out}")
    cv2.destroyAllWindows()

    if args.rgb_dir or args.mask_dir or args.keypoint_dir:
        print("✓ exported raw frames:")
        if args.rgb_dir:      print(f"  RGB      → {args.rgb_dir}")
        if args.mask_dir:     print(f"  mask     → {args.mask_dir}")
        if args.keypoint_dir: print(f"  keypoint → {args.keypoint_dir}")


if __name__ == "__main__":
    main()


# #!/usr/bin/env python
# """
# Overlay camera0_mask on camera0_main_rgb and save/play the result.
# """

# import argparse
# import cv2
# import numpy as np
# import zarr
# from pathlib import Path

# # ------------------------------------------------------------------
# # make sure JPEG-XL codec used by the replay-buffer is registered
# from umi_day.common import import_umi_source        # noqa: F401
# from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
# register_codecs()
# # ------------------------------------------------------------------


# def parse_args() -> argparse.Namespace:
#     p = argparse.ArgumentParser()
#     p.add_argument("--replay", required=True,
#                    help="Path to replay_buffer_*.zarr or *.zarr.zip")
#     p.add_argument("--out", default=None,
#                    help="Output MP4 (omit for live window)")
#     p.add_argument("--alpha", type=float, default=0.35,
#                    help="Mask transparency (0–1, default 0.35)")
#     return p.parse_args()


# def open_replay(path: Path):
#     if path.suffix == ".zip":
#         store = zarr.ZipStore(str(path), mode="r")
#     else:
#         store = str(path)
#     return zarr.open(store, mode="r")


# def main() -> None:
#     args = parse_args()

#     rb_path = Path(args.replay).expanduser().resolve()
#     assert rb_path.exists(), rb_path
#     rb = open_replay(rb_path)

#     rgb  = rb["data"]["camera0_main_rgb"]           # (T,H,W,3) uint8
#     mask = rb["data"]["camera0_main_mask"][:]            # (T,H,W,1) uint8
#     mask = mask.squeeze(-1)                         # (T,H,W)

#     T, H, W, _ = rgb.shape
#     alpha = args.alpha
#     print(f"Loaded {T} frames  ({W}×{H}),  alpha={alpha}")

#     writer = None
#     if args.out:
#         fourcc = cv2.VideoWriter_fourcc(*"avc1")     # H.264/AVC
#         writer = cv2.VideoWriter(str(args.out), fourcc, 30, (W, H))
#         if not writer.isOpened():
#             raise RuntimeError("Could not open video writer")

#     for i in range(T):
#         frame = rgb[i].astype(np.float32)            # copy to float32
#         m = mask[i] > 0                              # boolean mask

#         if m.any():                                  # blend only if mask present
#             frame[m, 0] = (1 - alpha) * frame[m, 0]                  # R
#             frame[m, 1] = (1 - alpha) * frame[m, 1] + alpha * 255.0  # G
#             frame[m, 2] = (1 - alpha) * frame[m, 2]                  # B

#         frame_u8 = frame.astype(np.uint8)

#         if writer is not None:
#             writer.write(cv2.cvtColor(frame_u8, cv2.COLOR_RGB2BGR))
#         else:
#             cv2.imshow("mask overlay (ESC to quit)", frame_u8[..., ::-1])
#             if cv2.waitKey(1) == 27:   # ESC
#                 break

#     if writer is not None:
#         writer.release()
#         print(f"Saved → {args.out}")
#     cv2.destroyAllWindows()


# if __name__ == "__main__":
#     main()




# # check_replaybuffer_overlay.py ---------------------------------------
# import cv2
# import zarr
# import numpy as np
# from pathlib import Path
# from umi_day.common import import_umi_source   # ← adds diffusion_policy to PYTHONPATH
# from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
# register_codecs()          # registers JpegXl

# REPLAY_BUFFER = Path("/home/ryanzhang/projects/data/2025-05-09/2025-05-09-jack-test00/replay_buffer_2025-05-09-jack-test00.zarr.zip")
# OUT_MP4       = Path("overlay.mp4")          # e.g. Path("overlay.mp4")  or  None for live view
# ALPHA         = 0.35          # transparency of mask overlay

# # open store (ZipStore or directory)
# store = zarr.ZipStore(str(REPLAY_BUFFER), mode="r") \
#          if REPLAY_BUFFER.suffix == ".zip" else str(REPLAY_BUFFER)
# rb = zarr.open(store, mode='r')

# rgb   = rb["data"]["camera0_main_rgb"]     # (T,224,224,3) uint8
# mask  = rb["data"]["camera0_mask"][:]      # read entire mask (T,224,224,1)
# mask  = mask.squeeze(-1)                   # → (T,224,224)  uint8  {0,1}

# T, H, W, _ = rgb.shape
# print(f"{T} frames  -  overlay alpha={ALPHA}")

# # optionally create video writer
# vw = None
# if OUT_MP4:
#     OUT_MP4 = str(OUT_MP4)
#     vw = cv2.VideoWriter(
#         OUT_MP4,
#         cv2.VideoWriter_fourcc(*"avc1"), 30, (W, H)
#     )

# print(mask[0].min(), mask[0].max())

# for i in range(T):
#     frame = rgb[i]                         # (H,W,3)
#     m     = mask[i]                        # (H,W)
#     # make red overlay
#     red_overlay = np.zeros_like(frame)
#     red_overlay[..., 0] = 255            # pure red image

#     alpha_mask = (mask.astype(np.float32) * ALPHA)[..., None]

#     blended = frame.copy().astype(np.float32)
#     cv2.addWeighted(src1=red_overlay, alpha=alpha_mask,
#                 src2=blended,   beta=1.0-alpha_mask,
#                 gamma=0, dst=blended)

#     blended = blended.astype(np.uint8)    

#     if vw is not None:
#         vw.write(cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
#     else:
#         cv2.imshow("RGB + mask overlay", blended[..., ::-1])  # RGB→BGR
#         if cv2.waitKey(1) == 27: break        # esc to quit

# if vw is not None:
#     vw.release()
#     print(f"saved → {OUT_MP4}")
# else:
#     cv2.destroyAllWindows()
# # --------------------------------------------------------------------