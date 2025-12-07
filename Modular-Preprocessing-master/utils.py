import cv2
import numpy as np
import zarr
import numcodecs
import os
import shutil
from typing import Any, Dict, Optional
import tempfile
import pickle
from typing import List

class Utils:
    def __init__(self):
        pass

    def load_video(self, path: str) -> np.ndarray:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print(f"Error: Could not open video file {path}")
                return None

            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(rgb_frame)
            cap.release()
            if frames:
                video_array = np.stack(frames, axis=0) # (T, H, W, 3)
                return video_array
            else:
                print(f"Error: Could not load video file {path}")
                return None

    def load_data(self,path: str) -> np.ndarray:
        if path.endswith('.mp4'):
            result = self.load_video(path)
        elif path.endswith('.npy'):
            result = np.load(path)
        elif path.endswith('.zarr'):
            result = zarr.open(path, mode='r')['data']

        else:
            raise ValueError(f"Unsupported file type: {path}")
        if result is None:
            raise ValueError(f"Failed to load data from {path}")
        return result

    def save_array_as_zarr(self, data: np.ndarray, output_path: str, compressor: Optional=None, overwrite: bool=True,attrs: Optional[Dict[str,Any]]=None):
        if compressor is None:
            if data.ndim == 4:
                compressor = numcodecs.Blosc(cname='zstd', clevel=2, shuffle=numcodecs.Blosc.SHUFFLE)
                chunks = (1, data.shape[1], data.shape[2], data.shape[3])
            elif data.ndim == 2:
                compressor = numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.NOSHUFFLE)  # -> check with Huy if I should change this one, too
                chunks = (1, data.shape[1])
            else:
                raise ValueError(f"Unsupported data shape: {data.shape}")

        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        if os.path.exists(output_path) and overwrite:
            shutil.rmtree(output_path)

        root = zarr.open(output_path, mode='w')
        root.create_dataset('data', data=data, compressor=compressor, chunks=chunks, dtype=data.dtype)

    def save_group_as_zarr(self, data_dict: Dict[str, np.ndarray], output_path: str, compressor: Optional = None, overwrite: bool = True, attrs: Optional[Dict[str, Any]] = None):
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        if os.path.exists(output_path) and overwrite:
            shutil.rmtree(output_path)
        
        root = zarr.open_group(output_path, mode='w')

        for key, data in data_dict.items():
            if compressor is None:
                if data.ndim == 4:
                    cur_compressor = compressor = numcodecs.Blosc(cname='zstd', clevel=2, shuffle=numcodecs.Blosc.SHUFFLE)
                    chunks = (1, data.shape[1], data.shape[2], data.shape[3])
                elif data.ndim == 3:
                    cur_compressor = numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.SHUFFLE)
                    chunks = (1, data.shape[1], data.shape[2])
                elif data.ndim == 2:
                    cur_compressor = compressor = numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.SHUFFLE)
                    chunks = (1, data.shape[1])
                else:
                    raise ValueError(f"Unsupported data shape for key '{key}': {data.shape}")
            else:
                cur_compressor = compressor
                chunks = None
            
            root.create_dataset(
                name=key,
                data=data,
                compressor=cur_compressor,
                chunks=chunks,
                dtype=data.dtype
            )

        if attrs:
            root.attrs.update(attrs)


    def resize_video_array(self, video_array: np.ndarray, target_size: int) -> np.ndarray:
        assert video_array.ndim == 4, f"You must pass in a video: you passed in a {video_array.ndim}D array"

        resized_frames = [
            cv2.resize(frame, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            for frame in video_array
        ]
        return np.stack(resized_frames, axis=0)

    def concatenate_zarr_groups(self, zarr_paths: dict[int, str], keys: list[str], output_path: str, compressor = numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.BITSHUFFLE)):
        data = {key: [] for key in keys}
        ordered_zarr_paths = [zarr_paths[k] for k in sorted(zarr_paths)]

        for path in ordered_zarr_paths:
            group = zarr.open(path, mode='r')
            for key in keys:
                assert key in group, f"Key '{key}' missing in {path}"
                data[key].append(group[key][:])  # load to numpy

        # Handle multi-point concatenation
        concatenated_data = {}
        for key in keys:
            arrays = data[key]
            if not arrays:
                continue
                
            # Check if all arrays have the same shape (single-point format)
            if all(arr.shape == arrays[0].shape for arr in arrays):
                # Simple concatenation along time axis
                concatenated_data[key] = np.concatenate(arrays, axis=0)
            else:
                # Multi-point format - need to pad to max points
                max_points = max(arr.shape[0] for arr in arrays)
                
                # Pad all arrays to max_points (only pad the point dimension, not time)
                padded_arrays = []
                for arr in arrays:
                    if arr.shape[0] < max_points:
                        # Create padded array with same time dimension as original
                        if arr.ndim == 3:  # (N_points, T, 2)
                            padded = np.zeros((max_points, arr.shape[1], arr.shape[2]), dtype=arr.dtype)
                        elif arr.ndim == 2:  # (N_points, T)
                            padded = np.zeros((max_points, arr.shape[1]), dtype=arr.dtype)
                        else:
                            raise ValueError(f"Unsupported array shape: {arr.shape}")
                        padded[:arr.shape[0]] = arr
                        padded_arrays.append(padded)
                    else:
                        padded_arrays.append(arr)
                
                # Concatenate along time axis
                concatenated_data[key] = np.concatenate(padded_arrays, axis=1)

        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        root = zarr.open(output_path, mode='w')

        for key in keys:
            array = concatenated_data[key]  
            root.create_dataset(
                key,
                data=array,
                chunks=(1,) + array.shape[1:],  
                compressor=compressor
            )

        print(f"Concatenated {len(ordered_zarr_paths)} zarr groups into {output_path}")

    def pad_zarr_to_video_length(self, stitched_path: str, keys: list[str], total_frames: int, output_path: str, compressor=numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.SHUFFLE)):
        fill_values = {
            'pred_tracks': lambda shape: np.zeros(shape, dtype=np.float32),
            'pred_visible': lambda shape: np.full(shape, False, dtype=bool),
            'depths': lambda shape: np.full(shape, np.nan, dtype=np.float32),
            'masks': lambda shape: np.full(shape, False, dtype=bool)
        }

        stitched = zarr.open(stitched_path, mode='r')
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        root = zarr.open(output_path, mode='w')

        for key in keys:
            assert key in stitched, f"Key '{key}' missing in {stitched_path}"
            array = stitched[key]
            data_shape = array.shape
            assert data_shape[0] <= total_frames, f"Stitched data for key {key} is longer than original video"

            pad_len = total_frames - data_shape[0]
            full_shape = (total_frames,) + data_shape[1:]

            # Fill padded array
            if key in fill_values:
                fill_data = fill_values[key]((pad_len,) + data_shape[1:])
            else:
                fill_data = np.full((pad_len,) + data_shape[1:], 0, dtype=array.dtype)

            padded_array = np.concatenate([array[:], fill_data], axis=0)

            root.create_dataset(
                key,
                data=padded_array,
                chunks=(1,) + full_shape[1:],
                compressor=compressor
            )

        print(f"Padded {stitched_path} to {total_frames} frames and saved to {output_path}")

    def save_video_array_to_tmp(self, video_array: np.ndarray, output_path: str) -> str:
        T, H, W, C = video_array.shape
        assert C == 3, "Expected RGB video"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, 30, (W, H))
        
        for i in range(T):
            frame = video_array[i]
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)

        writer.release()
        return output_path 

    def concat_track_dicts(self, a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        out = {}
        for k in a.keys():
            av, bv = a[k], b[k]
            
            # Handle multi-point format: (N_points, T, 2) and (M_points, T, 2) for tracks
            if av.ndim == 3 and bv.ndim == 3:
                # Both are multi-point format
                if av.shape[2] != bv.shape[2]:
                    raise ValueError(f"Cannot concat key '{k}': coordinate dimensions don't match {av.shape} vs {bv.shape}")
                
                # Pad to the maximum number of points
                max_points = max(av.shape[0], bv.shape[0])
                
                # Pad arrays to have the same number of points
                av_padded = np.zeros((max_points, av.shape[1], av.shape[2]), dtype=av.dtype)
                bv_padded = np.zeros((max_points, bv.shape[1], bv.shape[2]), dtype=bv.dtype)
                
                av_padded[:av.shape[0]] = av
                bv_padded[:bv.shape[0]] = bv
                
                # Concatenate along time axis
                out[k] = np.ascontiguousarray(np.concatenate([av_padded, bv_padded], axis=1))
                
            # Handle visibility format: (N_points, T) and (M_points, T)
            elif av.ndim == 2 and bv.ndim == 2 and av.shape[1] != bv.shape[1]:
                # Different time lengths - this is expected for backward/forward concatenation
                # Pad to the maximum number of points
                max_points = max(av.shape[0], bv.shape[0])
                
                # Pad arrays to have the same number of points
                av_padded = np.zeros((max_points, av.shape[1]), dtype=av.dtype)
                bv_padded = np.zeros((max_points, bv.shape[1]), dtype=bv.dtype)
                
                av_padded[:av.shape[0]] = av
                bv_padded[:bv.shape[0]] = bv
                
                # Concatenate along time axis
                out[k] = np.ascontiguousarray(np.concatenate([av_padded, bv_padded], axis=1))
                
            # Handle single-point format: (T, 2) and (T, 2) - convert to multi-point
            elif av.ndim == 2 and bv.ndim == 2 and av.shape[1] == bv.shape[1]:
                if av.shape[1:] != bv.shape[1:]:
                    raise ValueError(f"Cannot concat key '{k}': coordinate dimensions don't match {av.shape} vs {bv.shape}")
                
                # Convert to multi-point format and concatenate
                av_mp = av.reshape(1, av.shape[0], av.shape[1])
                bv_mp = bv.reshape(1, bv.shape[0], bv.shape[1])
                out[k] = np.ascontiguousarray(np.concatenate([av_mp, bv_mp], axis=1))
                
            else:
                raise ValueError(f"Cannot concat key '{k}': unsupported dimensions {av.shape} vs {bv.shape}")
                
        return out

    def read_gripper_widths_pkl(self, gripper_widths_pkl_path: str) -> List[float]:
        assert os.path.exists(gripper_widths_pkl_path), f"Gripper widths pkl file {self.gripper_widths_pkl_path} does not exist"
        with open(gripper_widths_pkl_path, 'rb') as f:
            widths = []
            while True:
                try:
                    widths.append(pickle.load(f))
                except EOFError:
                    break
        print(f"Read {len(widths)} gripper widths from {gripper_widths_pkl_path}")
        return widths

    def coordinates_to_binary_frames(self, pred_tracks: np.ndarray, pred_visible: np.ndarray, frame_shape: tuple) -> np.ndarray:
        """
        Convert coordinate-based tracking data to binary frames.
        
        Args:
            pred_tracks: (N_points, T, 2) - coordinates of tracked points
            pred_visible: (N_points, T) - visibility flags for each point
            frame_shape: (H, W) - height and width of frames
            
        Returns:
            binary_frames: (T, H, W) - boolean array where True indicates tracked points
        """
        H, W = frame_shape
        N_points, T, _ = pred_tracks.shape
        
        # Initialize binary frames
        binary_frames = np.zeros((T, H, W), dtype=bool)
        
        # For each frame and each point
        for t in range(T):
            for n in range(N_points):
                if pred_visible[n, t]:  # Point is visible
                    x, y = pred_tracks[n, t]
                    x, y = int(round(x)), int(round(y))
                    
                    # Ensure coordinates are within bounds
                    if 0 <= x < W and 0 <= y < H:
                        binary_frames[t, y, x] = True
        
        return binary_frames

    def create_binary_frames_video(self, binary_frames: np.ndarray, output_path: str, fps: int = 30, radius: int = 5) -> None:
        """
        Create a video visualization of binary frames.
        
        Args:
            binary_frames: (T, H, W) - boolean array where True indicates tracked points
            output_path: path to save the video
            fps: frames per second for the output video
            radius: radius of circles to draw for tracked points
        """
        import cv2
        
        T, H, W = binary_frames.shape
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
        
        for t in range(T):
            # Start with black frame
            frame_bgr = np.zeros((H, W, 3), dtype=np.uint8)
            
            # Find coordinates where binary_frames[t] is True
            y_coords, x_coords = np.where(binary_frames[t])
            
            # Draw circles at each tracked point location
            for x, y in zip(x_coords, y_coords):
                cv2.circle(frame_bgr, (x, y), radius, (255, 255, 255), -1)  # White filled circle
            
            # Add frame number text
            cv2.putText(frame_bgr, f"Frame {t}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            out.write(frame_bgr)
        
        out.release()
        print(f"Binary frames video saved to: {output_path}")

    def create_overlay_video(self, original_video: np.ndarray, binary_frames: np.ndarray, output_path: str, fps: int = 30, radius: int = 5) -> None:
        """
        Create a video by overlaying binary frames onto the original video.
        
        Args:
            original_video: (T, H, W, 3) - original video frames
            binary_frames: (T, H, W) - boolean array where True indicates tracked points
            output_path: path to save the video
            fps: frames per second for the output video
            radius: radius of circles to draw for tracked points
        """
        import cv2
        
        T, H, W, C = original_video.shape
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
        
        for t in range(T):
            # Start with original video frame
            frame = original_video[t].copy()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Find coordinates where binary_frames[t] is True
            y_coords, x_coords = np.where(binary_frames[t])
            
            # Draw circles at each tracked point location
            for x, y in zip(x_coords, y_coords):
                cv2.circle(frame_bgr, (x, y), radius, (0, 255, 0), -1)  # Green filled circle
                cv2.circle(frame_bgr, (x, y), radius + 2, (255, 255, 255), 2)  # White border
            
            out.write(frame_bgr)
        
        out.release()
        print(f"Overlay video saved to: {output_path}")

    def create_primitive_separated_zarr(self, 
                                      pick_tracks: np.ndarray, 
                                      pick_visible: np.ndarray,
                                      place_tracks: np.ndarray, 
                                      place_visible: np.ndarray,
                                      frame_shape: tuple,
                                      first_closed_frame_idx: int,
                                      total_video_frames: int,
                                      output_path: str,
                                      compressor = numcodecs.Blosc(cname='zstd', clevel=7, shuffle=numcodecs.Blosc.BITSHUFFLE)) -> None:
        """
        Create a zarr with separate boolean channels for pick and place primitives.
        Creates a 4D zarr with shape (T, H, W, 2) where:
        - Channel 0: pick primitive (boolean)
        - Channel 1: place primitive (boolean)
        
        Args:
            pick_tracks: (1, T_pick, 2) - single point tracked in pick phase
            pick_visible: (1, T_pick) - visibility for pick phase
            place_tracks: (N_place, T_place, 2) - multiple points tracked in place phase  
            place_visible: (N_place, T_place) - visibility for place phase
            frame_shape: (H, W) - height and width of frames
            first_closed_frame_idx: frame index where gripper closes (transition from pick to place)
            output_path: path to save the zarr file
            compressor: zarr compressor to use
        """
        H, W = frame_shape
        T_pick = pick_tracks.shape[1]
        T_place = place_tracks.shape[1]
        N_place = place_tracks.shape[0]
        T_tracked = T_pick + T_place  # Total tracked frames
        
        # Total frames: use full video length if provided, otherwise just tracked frames
        T_total = total_video_frames if total_video_frames is not None else T_tracked
        
        # Create the 4D array: (T, H, W, 2)
        # Channel 0: pick primitive (boolean)
        # Channel 1: place primitive (boolean)
        
        print(f"Creating primitive-separated zarr with shape ({T_total}, {H}, {W}, 2)")
        print(f"  Memory estimate: {T_total * H * W * 2 * 1 / (1024**3):.2f} GB")
        
        # Save to zarr (create empty zarr first)
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        
        root = zarr.open(output_path, mode='w')
        
        # Use the same chunking strategy as before: chunk by frame
        zarr_dataset = root.create_dataset(
            'binary_masks',
            shape=(T_total, H, W, 2),
            chunks=(1, H, W, 2),
            compressor=compressor,
            dtype=np.uint8  # Use uint8 for boolean values (0 or 1)
        )
        
        # Fill pick phase (frames 0 to first_closed_frame_idx-1)
        print(f"  Filling pick phase: frames 0-{T_pick-1}")
        for t in range(T_pick):
            # Create frame data for this time step
            frame_data = np.zeros((H, W, 2), dtype=np.uint8)
            
            if pick_visible[0, t]:  # Point is visible
                x, y = pick_tracks[0, t]
                x, y = int(round(x)), int(round(y))
                
                # Ensure coordinates are within bounds
                if 0 <= x < W and 0 <= y < H:
                    # Set pick channel to 1 for this point
                    frame_data[y, x, 0] = 1
            
            # Write entire frame at once
            zarr_dataset[t] = frame_data
        
        # Fill place phase (frames first_closed_frame_idx to end)
        print(f"  Filling place phase: frames {first_closed_frame_idx}-{T_total-1}")
        for t in range(T_place):
            global_t = first_closed_frame_idx + t
            
            # Create frame data for this time step
            frame_data = np.zeros((H, W, 2), dtype=np.uint8)
            
            for n in range(N_place):
                if place_visible[n, t]:  # Point is visible
                    x, y = place_tracks[n, t]
                    x, y = int(round(x)), int(round(y))
                    
                    # Ensure coordinates are within bounds
                    if 0 <= x < W and 0 <= y < H:
                        # Set place channel to 1 for this point
                        frame_data[y, x, 1] = 1
            
            # Write entire frame at once
            zarr_dataset[global_t] = frame_data
        
        # Fill remaining frames with zeros (padding to video length) - only if total_video_frames was provided
        if total_video_frames is not None and T_tracked < T_total:
            print(f"  Padding remaining frames: {T_tracked}-{T_total-1}")
            for t in range(T_tracked, T_total):
                # Create empty frame data
                frame_data = np.zeros((H, W, 2), dtype=np.uint8)
                zarr_dataset[t] = frame_data
        
        # Add metadata
        root.attrs.update({
            'shape': (T_total, H, W, 2),
            'pick_channel': 0,
            'place_channel': 1,
            'first_closed_frame_idx': first_closed_frame_idx,
            'T_pick': T_pick,
            'T_place': T_place,
            'frame_shape': frame_shape
        })
        
        print(f"✅ Created primitive-separated zarr with shape ({T_total}, {H}, {W}, 2)")
        print(f"  Pick phase: frames 0-{T_pick-1} (channel 0)")
        print(f"  Place phase: frames {first_closed_frame_idx}-{T_total-1} (channel 1)")
        print(f"  Saved to: {output_path}")
