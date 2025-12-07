import tqdm
import torch
import numpy as np
from typing import Tuple, Dict, Optional
from utils import Utils
from masks import Mask
import cv2

warned_about_grad = False

class TAPUtils:
    def __init__(self, get_trackwise_metrics=True, radius=8, threshold=0.5, use_certainty=False):
        self.get_trackwise_metrics = get_trackwise_metrics
        self.radius = radius
        self.threshold = threshold
        self.use_certainty = use_certainty

    def run_eval_per_frame(self, model, batch, get_trackwise_metrics=True, radius=8, threshold=0.5, use_certainty=False):
        if torch.is_grad_enabled() and not warned_about_grad:
            print("WARNING: TAPNext model is in training mode. This will cause the model to be in an inconsistent state.")
            warned_about_grad = True
        pred_tracks, track_logits, visible_logits, tracking_state = model(
            video=batch['video'][:, :1], query_points=batch['query_points']
        )
        pred_visible = visible_logits > 0
        pred_tracks, pred_visible = [pred_tracks.cpu()], [pred_visible.cpu()]
        pred_track_logits, pred_visible_logits = [track_logits.cpu()], [
            visible_logits.cpu()
        ]
        for frame in tqdm.tqdm(range(1, batch['video'].shape[1])):
            (
                curr_tracks,
                curr_track_logits,
                curr_visible_logits,
                tracking_state,
            ) = model(
            video=batch['video'][:, frame : frame + 1],
            state=tracking_state,
            )
            curr_visible = curr_visible_logits > 0
            # ***************************************************
            pred_tracks.append(curr_tracks.cpu())
            pred_visible.append(curr_visible.cpu())
            pred_track_logits.append(curr_track_logits.cpu())
            pred_visible_logits.append(curr_visible_logits.cpu())
        return pred_tracks, pred_visible, pred_track_logits, pred_visible_logits
    

    def make_query_points_from_xy(self, kps_xy_orig: np.ndarray, keypoint_frame_idx: int,
                              orig_hw: Tuple[int, int], model_hw: Tuple[int, int]) -> np.ndarray:
        H, W = orig_hw; mh, mw = model_hw
        sx, sy = mw / W, mh / H
        kps_xy_model = np.stack([kps_xy_orig[:, 0] * sx, kps_xy_orig[:, 1] * sy], axis=-1)
        qpts = np.stack([
            np.full((kps_xy_model.shape[0],), keypoint_frame_idx, np.float32),
            kps_xy_model[:, 1].astype(np.float32),
            kps_xy_model[:, 0].astype(np.float32),
        ], axis=-1)
        return qpts

    
    def track_tapnext_from_points_single_lastframe(
            self, 
            model, 
            video_np: np.ndarray,                # [T,H,W,3] RGB uint8
            pixel_locations_xy: np.ndarray,      # [K,2] (x,y) in ORIGINAL pixels at frame 0
            model_hw: Tuple[int, int] = (256, 256),
            device: str = "cuda",
            selection_target_xy_last: Optional[Tuple[float, float]] = None,  # centroid at LAST frame; if None, mean of visible
            # ---- Debug video options (all optional) ----
            debug_video_path: Optional[str] = None,
            debug_fps: Optional[int] = 30,
            seed_mask_frame0: Optional[np.ndarray] = None,  # (H,W) {0,1} to overlay on frame 0
            mask_alpha: float = 0.3,
            point_radius: int = 5,
        ) -> Dict[str, np.ndarray]:
    

            utils = Utils()   # your helper: resize_video_array, etc.
            tapu  = TAPUtils()  # your helper: make_query_points_from_xy

            # ---------- Shapes & tensors ----------
            T, H, W, _ = video_np.shape
            mh, mw = model_hw

            # Always seed at frame 0
            keypoint_frame_idx = 0

            # Resize video to model size (expects [T,mh,mw,3])
            vid_resized = utils.resize_video_array(video_np, mh)
            if vid_resized.shape[0] != T:
                raise ValueError(f"resize_video_array returned wrong T: {vid_resized.shape}")
            video_t = torch.from_numpy(vid_resized).float().div(255.0).unsqueeze(0).to(device)  # [1,T,mh,mw,3]

            # ---------- Query points from provided frame-0 pixels ----------
            pixel_locations_xy = np.asarray(pixel_locations_xy, dtype=np.float32)  # [K,2]
            qpts_np = self.make_query_points_from_xy(
                pixel_locations_xy, keypoint_frame_idx, (H, W), (mh, mw)
            )
            query_points = torch.from_numpy(qpts_np)[None].to(device)  # [1,K,3] (t,y,x) model-res

            # ---------- Roll TAPNext ----------
            pred_tracks, track_logits, visible_logits, state = model(video=video_t[:, :1], query_points=query_points)
            pred_visible = (visible_logits > 0)
            pred_tracks_list = [pred_tracks.cpu()]
            pred_visible_list = [pred_visible.cpu()]
            for t in range(1, T):
                curr_tracks, _, curr_visible_logits, state = model(video=video_t[:, t:t+1], state=state)
                pred_tracks_list.append(curr_tracks.cpu())
                pred_visible_list.append((curr_visible_logits > 0).cpu())

            # ---------- Stack & convert ----------
            # tracks_t: [1,K,T,2] (y,x) → swap to (x,y), rescale back to original
            tracks_t = torch.cat(pred_tracks_list, dim=1).transpose(1, 2)        # [1,K,T,2] (y,x)
            visible_bool_t = torch.cat(pred_visible_list, dim=1).transpose(1, 2) # [1,K,T,1] bool

            tracks_xy_model = tracks_t[..., [1, 0]].squeeze(0).numpy().astype(np.float32)  # [K,T,2] (x,y) model
            tracks_xy_orig = tracks_xy_model.copy()
            tracks_xy_orig[..., 0] *= (W / (mw if mw else 1))  # x -> original
            tracks_xy_orig[..., 1] *= (H / (mh if mh else 1))  # y -> original
            visible_np = visible_bool_t.squeeze(0).numpy().astype(np.uint8)       # [K,T,1]

            # ---------- Select at LAST frame ----------
            last_t = T - 1
            pts_last = tracks_xy_orig[:, last_t, :]           # [K,2]
            vis_mask = visible_np[:, last_t, 0].astype(bool)  # [K]

            if selection_target_xy_last is None:
                # centroid = mean of visible points (fallback to mean of all)
                target_last = pts_last[vis_mask].mean(axis=0) if np.any(vis_mask) else pts_last.mean(axis=0)
            else:
                target_last = np.asarray(selection_target_xy_last, dtype=np.float32)

            d2 = np.sum((pts_last - target_last[None, :])**2, axis=1)
            if np.any(vis_mask):
                candidate_idxs = np.where(vis_mask)[0]
                selected_index = int(candidate_idxs[np.argmin(d2[candidate_idxs])])
            else:
                selected_index = int(np.argmin(d2))

            # ---------- Slice only the selected point for return ----------
            pred_tracks_single  = tracks_xy_orig[selected_index, :, :].astype(np.float32)  # [T,2]
            pred_visible_single = visible_np[selected_index, :, :].astype(np.uint8)        # [T,1]

            # ---------- Optional debug video ----------
            if debug_video_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(debug_video_path, fourcc, float(debug_fps if debug_fps else 30), (W, H))

                # color palette
                rng = np.random.default_rng(123)
                K = tracks_xy_orig.shape[0]
                colors = [tuple(int(c) for c in rng.integers(0, 255, size=3)) for _ in range(K)]
                selected_color = (0, 255, 255)  # yellow
                centroid_color = (255, 0, 255)  # magenta

                # pre-make a colored mask for frame 0 (if provided)
                mask0_bgr = None
                if seed_mask_frame0 is not None:
                    m0 = seed_mask_frame0.astype(np.uint8)
                    if m0.shape != (H, W):
                        m0 = cv2.resize(m0, (W, H), interpolation=cv2.INTER_NEAREST)
                    mask0_bgr = np.zeros((H, W, 3), dtype=np.uint8)
                    mask0_bgr[m0 > 0] = (0, 0, 255)  # red

                # draw loop
                for t in range(T):
                    # frame: RGB -> BGR for drawing
                    frame_bgr = cv2.cvtColor(video_np[t], cv2.COLOR_RGB2BGR)

                    # overlay seed mask only on frame 0
                    if mask0_bgr is not None and t == 0:
                        frame_bgr = cv2.addWeighted(mask0_bgr, float(mask_alpha), frame_bgr, 1.0 - float(mask_alpha), 0)

                    # draw all visible points
                    for k in range(K):
                        if visible_np[k, t, 0] == 0:
                            continue
                        x, y = tracks_xy_orig[k, t]
                        xi, yi = int(round(x)), int(round(y))
                        if 0 <= xi < W and 0 <= yi < H:
                            col = colors[k]
                            cv2.circle(frame_bgr, (xi, yi), point_radius, col, -1)

                    # highlight the selected point
                    xs, ys = pred_tracks_single[t]
                    xsi, ysi = int(round(xs)), int(round(ys))
                    if 0 <= xsi < W and 0 <= ysi < H:
                        cv2.circle(frame_bgr, (xsi, ysi), max(point_radius+2, point_radius*2), selected_color, 2)
                        cv2.circle(frame_bgr, (xsi, ysi), max(2, point_radius-1), selected_color, -1)

                    # draw centroid used for selection (last-frame centroid)
                    if t == last_t:
                        cx, cy = float(target_last[0]), float(target_last[1])
                        cxi, cyi = int(round(cx)), int(round(cy))
                        if 0 <= cxi < W and 0 <= cyi < H:
                            try:
                                cv2.drawMarker(frame_bgr, (cxi, cyi), centroid_color,
                                            markerType=cv2.MARKER_TILTED_CROSS, markerSize=18, thickness=2, line_type=cv2.LINE_AA)
                            except AttributeError:
                                cv2.line(frame_bgr, (cxi-10, cyi), (cxi+10, cyi), centroid_color, 2, cv2.LINE_AA)
                                cv2.line(frame_bgr, (cxi, cyi-10), (cxi, cyi+10), centroid_color, 2, cv2.LINE_AA)
                            cv2.putText(frame_bgr, "centroid (last frame)", (max(0,cxi+8), max(12,cyi-8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, centroid_color, 2, cv2.LINE_AA)

                    # top banner
                    banner_h = max(36, int(0.06 * H))
                    cv2.rectangle(frame_bgr, (0, 0), (W, banner_h), (0, 0, 0), thickness=-1)
                    txt = f"t={t}/{T-1}  selected_idx={selected_index}"
                    cv2.putText(frame_bgr, txt, (12, int(banner_h*0.75)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

                    writer.write(frame_bgr)

                writer.release()
                print(f"[debug] wrote debug video to: {debug_video_path}")

            # ---------- keep return IDENTICAL to before ----------
            return {
                "pred_tracks":  pred_tracks_single,   # [T,2] (x,y) original pixels
                "pred_visible": pred_visible_single   # [T,1] {0,1}
            }

    
    def track_tapnext_single_point_chunked(
        self,
        model,                                # TAPNext already constructed & ckpt restored
        video_np: np.ndarray,                 # [T,H,W,3] RGB uint8
        pixel_xy: Tuple[float, float],        # (x, y) in original pixels at the very first local frame
        model_hw: Tuple[int, int] = (256, 256),
        device: str = "cuda",
        chunk_size: int = 500,
        overlap: int = 5,
    ) -> Dict[str, np.ndarray]:

        # ---- Shapes & prep ----
        T, H, W, _ = video_np.shape
        mh, mw = model_hw

        utils = Utils()
        vid_resized = utils.resize_video_array(video_np, mh)  # [T,mh,mw,3] uint8
        if vid_resized.shape[0] != T:
            raise ValueError(f"resize_video_array returned wrong T: {vid_resized.shape}")

        pred_tracks_out = np.full((T, 2), np.nan, dtype=np.float32)  # (x,y)
        pred_visible_out = np.zeros((T, 1), dtype=np.uint8)

        start = 0
        # Seed for the very first chunk: provided pixel_xy at the first local frame (0)
        next_seed_xy = np.asarray(pixel_xy, dtype=np.float32)
        next_seed_local = 0  # the query lives at the first frame of the chunk

        while start < T:
            end = min(start + chunk_size, T)
            L = end - start
            chunk = vid_resized[start:end]  # [L,mh,mw,3]

            # ---- Build query for this chunk ----
            # Seed is at local frame next_seed_local with coordinates next_seed_xy in original pixels
            # We pass it as (t,y,x) in model space.
            qpts_np = self.make_query_points_from_xy(
                np.asarray([next_seed_xy], np.float32),
                keypoint_frame_idx=next_seed_local,
                orig_hw=(H, W),
                model_hw=(mh, mw),
            )  # [1,3]
            query_points = torch.from_numpy(qpts_np)[None].to(device)  # [1,1,3]
            video_t = torch.from_numpy(chunk).float().div(255.0).unsqueeze(0).to(device)  # [1,L,mh,mw,3]

            # ---- Run TAPNext across the chunk ----
            pred_tracks, track_logits, visible_logits, state = model(
                video=video_t[:, :1], query_points=query_points
            )
            pred_visible = (visible_logits > 0)
            pred_tracks_list = [pred_tracks.cpu()]
            pred_visible_list = [pred_visible.cpu()]

            for t_local in range(1, L):
                curr_tracks, _, curr_visible_logits, state = model(
                    video=video_t[:, t_local:t_local+1], state=state
                )
                pred_tracks_list.append(curr_tracks.cpu())
                pred_visible_list.append((curr_visible_logits > 0).cpu())

            # ---- Stack & convert to original pixels ----
            tracks_t = torch.cat(pred_tracks_list, dim=1).transpose(1, 2)           # [1,1,L,2] (y,x)
            visible_bool_t = torch.cat(pred_visible_list, dim=1).transpose(1, 2)    # [1,1,L,1]

            tracks_xy_model = tracks_t[..., [1, 0]].squeeze(0).squeeze(0).numpy().astype(np.float32)  # [L,2] (x,y) in model
            chunk_tracks_xy = tracks_xy_model.copy()
            chunk_tracks_xy[..., 0] *= (W / (mw if mw else 1))  # x back to original
            chunk_tracks_xy[..., 1] *= (H / (mh if mh else 1))  # y back to original
            chunk_visible = visible_bool_t.squeeze(0).squeeze(0).numpy().astype(np.uint8)  # [L,1]

            # ---- Write into global arrays ----
            pred_tracks_out[start:end] = chunk_tracks_xy
            pred_visible_out[start:end] = chunk_visible

            # ---- Choose the next chunk start (your rule) ----
            if end >= T:
                break  # finished

            # 1) most recent visible in overlap
            ovl_lo = max(start, end - overlap)
            next_start = None
            for t_global in range(end - 1, ovl_lo - 1, -1):
                if pred_visible_out[t_global, 0] == 1:
                    next_start = t_global
                    break

            # 2) if none visible in overlap, pick last visible anywhere in the current chunk
            if next_start is None:
                for t_global in range(end - 1, start - 1, -1):
                    if pred_visible_out[t_global, 0] == 1:
                        # ensure progress; if equals current start, it would stall
                        if t_global > start:
                            next_start = t_global
                        break

            # 3) if still none, fall back to default stride
            if next_start is None:
                next_start = end - overlap if overlap > 0 else end

            # Safety: ensure we move forward; if not, nudge to default stride
            if next_start <= start:
                candidate = end - overlap if overlap > 0 else end
                next_start = candidate if candidate > start else end  # last resort: jump to end

            # Prepare seed for next chunk: use the predicted position at next_start
            next_seed_xy = pred_tracks_out[next_start].astype(np.float32)
            next_seed_local = 0  # query at local frame 0 of the next chunk
            start = next_start  # dynamic chunk start (e.g., 50 → 150)

        return {
            "pred_tracks":  pred_tracks_out,   # [T,2] (x,y)
            "pred_visible": pred_visible_out,  # [T,1]
        }

        # ==============================
    # Chunked multipoint tracker on a reversed clip (seed frame first)
    # ==============================
    def track_points_backwards_chunked_multipoint(
        self, 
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


    def generate_grid_points_in_box(self, lx: int, uy: int, rx: int, ly: int, rows: int, cols: int) -> np.ndarray:
        """Generate (x,y) grid points strictly inside the ROI box (inclusive)."""
        w = max(1, rx - lx + 1)
        h = max(1, ly - uy + 1)
        xs = (np.arange(cols) + 0.5) * (w / cols) + lx
        ys = (np.arange(rows) + 0.5) * (h / rows) + uy
        xv, yv = np.meshgrid(xs, ys)
        return np.stack([xv.ravel(), yv.ravel()], axis=-1).astype(np.float32)
    
    def make_roi_box(self, H: int, W: int, left_x: int, upper_y: int, right_x: int, lower_y: int) -> Tuple[int, int, int, int]:
        """Clamp and return a valid (lx, uy, rx, ly) ROI box within the frame."""
        lx = max(0, min(W - 1, int(left_x)))
        rx = max(0, min(W - 1, int(right_x)))
        uy = max(0, min(H - 1, int(upper_y)))
        ly = max(0, min(H - 1, int(lower_y)))
        if rx < lx: lx, rx = rx, lx
        if ly < uy: uy, ly = ly, uy
        return lx, uy, rx, ly

    # ==============================
    # K=2 clustering + 20% height threshold
    # ==============================
    def _kmeans_1d_k2(self, values: np.ndarray, max_iters: int = 100):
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
        self,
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

        labels, centers = self._kmeans_1d_k2(motion, max_iters=100)
        high_idx = np.where(labels == 1)[0]

        # absolute pixel threshold (e.g., 20% of image height)
        thresh_px = float(min_frac_height) * float(image_height)
        high_idx = high_idx[motion[high_idx] >= thresh_px]

        # fallback: if all filtered out, keep the max-motion point
        if high_idx.size == 0 and N > 0:
            high_idx = np.array([int(np.argmax(motion))], dtype=int)

        return high_idx, labels, centers, motion, thresh_px

    def create_visualization_points_only(
        self,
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
        import cv2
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

                                    