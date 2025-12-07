import zarr
import cv2
import numpy as np
import os
import torch
from tqdm import tqdm

class Visualizer:
    def __init__(self, output_folder: str, demo_name: str, demo_data_path: str):
        self.output_folder = output_folder
        self.demo_name = demo_name
        self.demo_data_path = demo_data_path

    def zarr_to_video(self, zarr_path: str, output_path: str = None, fps: int = 60,
                  zarr_key: str = "depths", colormap=cv2.COLORMAP_INFERNO, overlay_original_video: bool = False) -> str:
        print("IN ZARR_TO_VIDEO")

        if output_path is None:
            output_path = os.path.join(self.output_folder, f"{self.demo_name}.mp4")

        # Open the Zarr group and retrieve the specified dataset
        print(f"ZARR PATH: {zarr_path}")
        z = zarr.open_group(zarr_path, mode='r')

        if zarr_key not in z:
            raise KeyError(f"Zarr key '{zarr_key}' not found in {zarr_path}. Available keys: {list(z.array_keys())}")

        array = z[zarr_key]  # zarr.core.Array
        print(f"Loaded Zarr array with shape {array.shape} and dtype {array.dtype}")

        if array.ndim != 4 or array.shape[-1] not in (1, 3):
            raise ValueError(f"Expected shape (T, H, W, 1 or 3), got {array.shape}")

        T, H, W, C = array.shape

        # Make width/height divisible by 2
        if W % 2 != 0:
            W -= 1
        if H % 2 != 0:
            H -= 1

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer at {output_path}")

        cap = None
        # Try opening original video (optional, only needed for overlay)
        if (overlay_original_video):
            original_video_path = getattr(self, "demo_data_path", None)
            if original_video_path and os.path.exists(original_video_path):
                cap = cv2.VideoCapture(original_video_path)
                if not cap.isOpened():
                    cap = None
                    print(f"Warning: could not open video at {original_video_path} for overlay.")

        for i in tqdm(range(T), desc="Writing video"):
            frame = array[i]  # shape: (H, W, C)
            frame = np.squeeze(frame)

            if C == 1:
                normed = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                colored = cv2.applyColorMap(normed, colormap)
            else:
                colored = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)

            # Optional overlay on original video
            if cap:
                ret, original_frame = cap.read()
                if not ret:
                    print(f"Warning: failed to read frame {i} from original video")
                    break
                original_frame = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
                # Resize to match
                if colored.shape[:2] != original_frame.shape[:2]:
                    colored = cv2.resize(colored, (original_frame.shape[1], original_frame.shape[0]))

                # Ensure 3-channel
                if colored.ndim == 2:
                    colored = cv2.cvtColor(colored, cv2.COLOR_GRAY2BGR)
                if original_frame.ndim == 2:
                    original_frame = cv2.cvtColor(original_frame, cv2.COLOR_GRAY2BGR)

                blended = cv2.addWeighted(original_frame, 0.4, colored, 0.6, 0)
                rgb_frame = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
            else:
                rgb_frame = colored

            # Resize to match writer dimensions
            if rgb_frame.shape[:2] != (H, W):
                rgb_frame = cv2.resize(rgb_frame, (W, H))

            writer.write(rgb_frame)

        if cap:
            cap.release()
        writer.release()

        print(f"Video saved to {output_path}")
        return output_path



class TapVisualizer:
    def __init__(self):
        pass

    def zarr_to_video_with_overlay(self, zarr_path: str, video_path: str, output_path: str = None, fps: int = 60) -> str:
        print("IN ZARR_TO_VIDEO_WITH_OVERLAY")

        if output_path is None:
            output_path = os.path.join(self.output_folder, f"{self.demo_name}.mp4")

        # Load mask
        z = zarr.open(zarr_path, mode='r')
        print(f"ZARR PATH: {zarr_path}")
        print(f"VIDEO PATH: {video_path}")
        mask_array = z['data']
        assert mask_array.ndim == 4 and mask_array.shape[-1] == 1
        
        print(f"Loaded mask array shape: {mask_array.shape}, dtype: {mask_array.dtype}")
        print(f"Mask values: min={mask_array.min()}, max={mask_array.max()}")
        print(f"Total non-zero pixels: {np.sum(mask_array > 0)}")

        # Load original video
        cap = cv2.VideoCapture(video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        assert len(frames) == mask_array.shape[0], f"Frame mismatch: video has {len(frames)}, zarr has {mask_array.shape[0]}"

        H, W = mask_array.shape[1:3]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

        for i in range(len(frames)):
            frame = frames[i].copy()
            mask = mask_array[i, :, :, 0]

            # Debug: print mask info
            if np.any(mask):
                ys, xs = np.where(mask)
                print(f"Frame {i}: Found {len(xs)} mask pixels, coords: x={xs[:5]}, y={ys[:5]}")
                
                # Draw red circles at mask locations
                for y, x in zip(ys, xs):
                    cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)  # Red circle
            else:
                print(f"Frame {i}: No mask pixels found")

            writer.write(frame)

        writer.release()
        print(f"Video saved to {output_path}")
        return output_path
    

    def create_tracking_video(self, original_video, pred_tracks, pred_visible, output_path="tracking_output.mp4", radius=10, original_resolution=None, model_resolution=256):
        # Get video properties
        T, H, W, C = original_video.shape
        fps = 60  # You can adjust this or get it from the original video

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

        # Convert Zarr arrays to NumPy arrays
        tracks_np = pred_tracks[:]  # Shape (N_points, T, 2) or (T, 2)
        visible_np = pred_visible[:]  # Shape (N_points, T) or (T, 1) or (T,)

        # Handle multi-point format
        if tracks_np.ndim == 3:
            # Multi-point format: (N_points, T, 2)
            N_points, T_tracks, _ = tracks_np.shape
            print(f"Multi-point visualization: {N_points} points over {T_tracks} frames")
            
            # Generate colors for each point
            colors = []
            for i in range(N_points):
                hue = int(180 * i / max(1, N_points - 1))  # Spread hues across spectrum
                color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
                colors.append(tuple(map(int, color)))
        else:
            # Single-point format: (T, 2) - convert to multi-point
            tracks_np = tracks_np.reshape(1, tracks_np.shape[0], tracks_np.shape[1])
            if visible_np.ndim == 1:
                visible_np = visible_np.reshape(1, visible_np.shape[0])
            elif visible_np.ndim == 2 and visible_np.shape[1] == 1:
                visible_np = visible_np.reshape(1, visible_np.shape[0])
            N_points = 1
            colors = [(0, 255, 0)]  # Green for single point

        # Draw tracked keypoints
        for frame_idx in range(T):
            frame = original_video[frame_idx].copy()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # Draw all points for this frame
            for point_idx in range(N_points):
                if frame_idx < tracks_np.shape[1] and visible_np[point_idx, frame_idx]:
                    x, y = int(tracks_np[point_idx, frame_idx, 0]), int(tracks_np[point_idx, frame_idx, 1])
                    x = max(0, min(x, W - 1))
                    y = max(0, min(y, H - 1))
                    cv2.circle(frame_bgr, (x, y), radius, colors[point_idx], -1)      # colored dot
                    cv2.circle(frame_bgr, (x, y), radius + 2, (255, 255, 255), 2)  # white border

            out.write(frame_bgr)

        out.release()
        print(f"Tracking video saved to: {output_path}")

class SAMVisualizer:
    def __init__(self, output_folder: str, demo_name: str, demo_data_path: str):
        self.output_folder = output_folder
        self.demo_name = demo_name
        self.demo_data_path = demo_data_path

    def overlay_mask_on_video(self, zarr_path: str, zarr_key: str = "masks", output_path: str = None, fps: int = 60, mask_color=(0, 255, 0), alpha=0.5) -> str:
        if output_path is None:
            output_path = os.path.join(self.output_folder, f"{self.demo_name}.mp4")

        # Load Zarr mask
        z = zarr.open(zarr_path, mode="r")
        if zarr_key not in z:
            raise KeyError(f"Zarr key '{zarr_key}' not found in {zarr_path}. Available keys: {list(z.array_keys())}")

        mask_array = z[zarr_key][:]
        assert mask_array.ndim == 4 and mask_array.shape[-1] == 1, f"Expected mask shape (T, H, W, 1), got {mask_array.shape}"
        mask_array = mask_array.squeeze(-1)  # (T, H, W)

        # Open original video
        cap = cv2.VideoCapture(self.demo_data_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        assert len(frames) == mask_array.shape[0], f"Video has {len(frames)} frames, but mask has {mask_array.shape[0]}"

        H, W = mask_array.shape[1:]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

        for i in range(len(frames)):
            frame = frames[i].copy()
            mask = mask_array[i].astype(bool)

            # Create overlay
            overlay = np.zeros_like(frame, dtype=np.uint8)
            overlay[mask] = mask_color  # Apply mask color only where True

            blended = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0.0)
            bgr_frame = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
            writer.write(bgr_frame)

        writer.release()
        print(f"SAM mask overlay video saved to: {output_path}")
        return output_path

    def visualize_primitive(self, zarr_path: str, output_dir: str = None, fps: int = 60, 
                           point_radius: int = 5, overlay_original: bool = False) -> dict:
        """
        Create separate videos for pick and place channels from a primitive-separated zarr.
        
        Args:
            zarr_path: Path to the primitive-separated zarr file
            output_dir: Directory to save output videos (default: same as zarr_path)
            fps: Frames per second for output videos
            point_radius: Radius of circles to draw for tracked points
            overlay_original: Whether to overlay on original video (requires demo_data_path)
            
        Returns:
            dict: Paths to created videos {'pick_video': path, 'place_video': path}
        """
        print(f"Visualizing primitive-separated zarr: {zarr_path}")
        
        # Open the zarr file
        z = zarr.open(zarr_path, mode='r')
        
        if 'binary_masks' not in z:
            raise KeyError(f"'binary_masks' key not found in zarr. Available keys: {list(z.array_keys())}")
        
        data = z['binary_masks']
        attrs = dict(z.attrs)
        
        print(f"Loaded primitive data with shape: {data.shape}")
        print(f"Attributes: {attrs}")
        
        # Validate shape
        if data.ndim != 4:
            raise ValueError(f"Expected 4D primitive data (T, H, W, 2), got {data.ndim}D")
        
        T, H, W, channels = data.shape
        if channels != 2:
            raise ValueError(f"Expected 2 channels (pick and place), got {channels}")
        
        pick_channel = 0
        place_channel = 1
        
        # Set output directory
        if output_dir is None:
            output_dir = os.path.dirname(zarr_path)
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Load original video if overlay is requested
        original_frames = None
        if overlay_original and hasattr(self, 'demo_data_path') and os.path.exists(self.demo_data_path):
            print(f"Loading original video for overlay: {self.demo_data_path}")
            cap = cv2.VideoCapture(self.demo_data_path)
            original_frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                original_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()
            print(f"Loaded {len(original_frames)} original frames")
        
        # Create pick channel video
        pick_output_path = os.path.join(output_dir, "pick_channels.mp4")
        print(f"Creating pick channel video: {pick_output_path}")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        pick_writer = cv2.VideoWriter(pick_output_path, fourcc, fps, (W, H))
        
        # Create place channel video
        place_output_path = os.path.join(output_dir, "place_channels.mp4")
        print(f"Creating place channel video: {place_output_path}")
        place_writer = cv2.VideoWriter(place_output_path, fourcc, fps, (W, H))
        
        # Process each frame (memory-efficient: load one frame at a time)
        for t in tqdm(range(T), desc="Creating primitive videos"):
            # Get frame data: (H, W, 2) - load only this frame
            frame_data = data[t]  # This loads only one frame from the zarr
            
            # Create pick channel frame
            pick_frame = self._create_channel_frame(
                frame_data[:, :, :],  # All data
                original_frames[t] if original_frames and t < len(original_frames) else None,
                point_radius,
                (0, 255, 0),  # Green for pick
                f"Pick (Frame {t})",
                channel_type="pick",
                pick_channel=pick_channel
            )
            pick_writer.write(pick_frame)
            
            # Create place channel frame
            place_frame = self._create_channel_frame(
                frame_data[:, :, :],  # All data
                original_frames[t] if original_frames and t < len(original_frames) else None,
                point_radius,
                (0, 0, 255),  # Red for place
                f"Place (Frame {t})",
                channel_type="place",
                pick_channel=pick_channel
            )
            place_writer.write(place_frame)
        
        pick_writer.release()
        place_writer.release()
        
        print(f"✅ Pick channel video saved to: {pick_output_path}")
        print(f"✅ Place channel video saved to: {place_output_path}")
        
        return {
            'pick_video': pick_output_path,
            'place_video': place_output_path
        }
    
    def _create_channel_frame(self, frame_data, original_frame, point_radius, color, title, channel_type, pick_channel):
        """
        Create a single frame showing tracked points for a specific channel type.
        
        Args:
            frame_data: (H, W, 2) - frame data with pick and place channels
            original_frame: Original video frame for overlay (optional)
            point_radius: Radius of circles to draw
            color: BGR color for the points
            title: Title text to display
            channel_type: "pick" or "place" to determine which channel to show
            pick_channel: Index of pick channel (0)
            
        Returns:
            BGR frame ready for video writing
        """
        H, W = frame_data.shape[:2]
        
        # Start with black frame or original frame
        if original_frame is not None:
            # Resize original frame to match data dimensions
            if original_frame.shape[:2] != (H, W):
                original_frame = cv2.resize(original_frame, (W, H))
            frame = cv2.cvtColor(original_frame, cv2.COLOR_RGB2BGR)
        else:
            frame = np.zeros((H, W, 3), dtype=np.uint8)
        
        # Find tracked points based on channel type
        if channel_type == "pick":
            # Check pick channel (channel 0)
            mask = frame_data[:, :, pick_channel] > 0  # (H, W)
        elif channel_type == "place":
            # Check place channel (channel 1)
            place_channel = 1 - pick_channel  # Should be 1
            mask = frame_data[:, :, place_channel] > 0  # (H, W)
        else:
            raise ValueError(f"Unknown channel_type: {channel_type}")
        
        # Find coordinates where points are tracked
        y_coords, x_coords = np.where(mask)
        
        # Draw circles at tracked point locations
        for x, y in zip(x_coords, y_coords):
            cv2.circle(frame, (x, y), point_radius, color, -1)  # Filled circle
            cv2.circle(frame, (x, y), point_radius + 2, (255, 255, 255), 2)  # White border
        
        # Add title and info
        cv2.putText(frame, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Points: {len(x_coords)}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame