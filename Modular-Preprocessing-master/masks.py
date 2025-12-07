import numpy as np
import cv2

class Mask:
    def __init__(self):
        pass

    @staticmethod
    def _line_x_of_y(p_base: np.ndarray, p_tip: np.ndarray):
        x0, y0 = p_base
        x1, y1 = p_tip
        if abs(y1 - y0) < 1e-6:
            m = 0.0
        else:
            m = (x1 - x0) / (y1 - y0)  # dx/dy
        b = x0 - m * y0
        return lambda y: m * y + b

    def create_gripper_mask(
        self,
        gripper_width_m: float,
        fully_open_width: float,
        H: int,
        W: int,
        extend_up_ratio: float = 0.05,
        mask_width_scale: float = 1.0,
    ) -> np.ndarray:
        # 1) Open-geometry anchors
        left_tip_open  = np.array([0.3542 * W, 0.7264 * H], dtype=np.float32)
        right_tip_open = np.array([0.6500 * W, 0.7264 * H], dtype=np.float32)
        left_base_open = np.array([0.2760 * W, 1.0000 * H], dtype=np.float32)
        right_base_open= np.array([0.7188 * W, 1.0000 * H], dtype=np.float32)

        # 2) Move the top up
        top_y = max(0.0, float(left_tip_open[1] - extend_up_ratio * H))
        base_y = float(H - 1)  # inside image

        # 3) Side lines x(y)
        xL_of_y = self._line_x_of_y(left_base_open, left_tip_open)
        xR_of_y = self._line_x_of_y(right_base_open, right_tip_open)

        # 4) Open width/center at top & base
        xL_top_open = float(xL_of_y(top_y));  xR_top_open = float(xR_of_y(top_y))
        width_top_open = max(1e-6, xR_top_open - xL_top_open)
        center_top = 0.5 * (xL_top_open + xR_top_open)

        xL_base_open = float(xL_of_y(base_y)); xR_base_open = float(xR_of_y(base_y))
        width_base_open = max(1e-6, xR_base_open - xL_base_open)
        center_base = 0.5 * (xL_base_open + xR_base_open)

        # 5) meters → pixels at TOP; s shared across heights
        ratio_top = width_top_open / max(1e-6, fully_open_width)  # px/m
        desired_top_width_px = float(np.clip(gripper_width_m * ratio_top * mask_width_scale, 0.0, width_top_open))
        s = desired_top_width_px / width_top_open  # = (gripper_width_m / fully_open_width) * mask_width_scale

        # 6) New left/right at top & base
        half_top = 0.5 * s * width_top_open
        xL_top = center_top - half_top; xR_top = center_top + half_top

        half_base = 0.5 * s * width_base_open
        xL_base = center_base - half_base; xR_base = center_base + half_base

        # 7) Polygon, clamp, rasterize
        pts = np.array([[xL_top, top_y], [xR_top, top_y], [xR_base, base_y], [xL_base, base_y]], dtype=np.float32)
        pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
        pts_i32 = pts.astype(np.int32)

        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [pts_i32], 1)
        return mask

    def sample_keypoints_from_vertical_edges(self, mask: np.ndarray, num_points: int=10, edge_thickness: int=2) -> np.ndarray:
        mask_y, mask_x = np.where(mask > 0)
        if len(mask_x) == 0:
            return np.array([])
        
        top_y = np.min(mask_y)
        bottom_y = np.min(mask_y) + (np.max(mask_y) - np.min(mask_y)) // 2

        top_mask = mask[top_y, :]
        bottom_mask = mask[bottom_y, :]

        top_left_x = np.where(top_mask > 0)[0][0]
        top_right_x = np.where(top_mask > 0)[0][-1]
        bottom_left_x = np.where(bottom_mask > 0)[0][0]
        bottom_right_x = np.where(bottom_mask > 0)[0][-1]

        points_per_edge = num_points // 2
        keypoints = []

        y_positions_left = np.linspace(top_y, bottom_y, points_per_edge, dtype=int)
        for i, y in enumerate(y_positions_left):
            t = i / (points_per_edge - 1)
            x = int(top_left_x + t * (bottom_left_x - top_left_x))
            keypoints.append([x, y])

        y_positions_right = np.linspace(top_y, bottom_y, points_per_edge, dtype=int)
        for i, y in enumerate(y_positions_right):
            t = i / (points_per_edge - 1)
            x = int(top_right_x + t * (bottom_right_x - top_right_x))
            keypoints.append([x, y])

        return np.array(keypoints).astype(np.float32)

    def create_binary_masks_from_tracks(self, tracks: np.ndarray, visibles: np.ndarray, height: int, width: int, num_frames: int) -> np.ndarray:
        binary_masks = np.zeros((num_frames, height, width, 1), dtype=bool)
        assert(tracks.shape[1] == visibles.shape[1]), "tracks and visibles must have the same number of frames"
        assert(tracks.shape[1] == num_frames), "tracks must have the same number of frames as num_frames"

        for frame_idx in range(num_frames):
            frame_tracks = tracks[:, frame_idx]
            frame_visibles = visibles[:, frame_idx]

            for keypoint_idx in range(len(frame_tracks)):
                if frame_visibles[keypoint_idx]:
                    x, y, = frame_tracks[keypoint_idx]
                    x_int, y_int = int(round(x)), int(round(y))
                    if 0 <= x_int < width and 0 <= y_int < height:
                        binary_masks[frame_idx, y_int, x_int, 0] = True
        return binary_masks

    def uniform_points_in_mask(self, mask: np.ndarray, K: int = 36, seed: int = 0) -> np.ndarray:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            raise ValueError("Mask has no positive pixels.")
        pts = np.stack([xs, ys], axis=1).astype(np.float32)  # (N,2) (x,y)
        rng = np.random.default_rng(seed)
        K = int(min(K, len(pts)))
        first = int(rng.integers(0, len(pts)))
        chosen_idx = [first]; last = pts[first]
        d2 = np.full(len(pts), np.inf, dtype=np.float64)
        for _ in range(1, K):
            diff = pts - last
            d2 = np.minimum(d2, (diff[:, 0] ** 2 + diff[:, 1] ** 2))
            idx = int(np.argmax(d2))
            chosen_idx.append(idx); last = pts[idx]
        return pts[chosen_idx]  # (K,2)
    
    def centroid_from_mask(self, mask: np.ndarray) -> np.ndarray:
        kps = self.sample_keypoints_from_vertical_edges(mask, num_points=10)
        if kps.size > 0:
            return kps.mean(axis=0)
        ys, xs = np.where(mask > 0)
        if xs.size == 0:
            return np.array([0.0, 0.0], dtype=np.float32)
        return np.array([xs.mean(), ys.mean()], dtype=np.float32)

        
