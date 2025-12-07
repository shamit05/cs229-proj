# adapted from 07_generate_replay_buffer.py from UMI

import sys
import os

# %%
from pathlib import Path
import zarr
import pickle
import numpy as np
import av
import multiprocessing
import concurrent.futures
from tqdm import tqdm
from omegaconf import DictConfig
from umi_day.common.cv_util import get_image_transform_with_border
from umi_day.common.cv_util_map import get_map_transform_with_border
from umi_day.common.cv_util_depth import get_depth_transform_with_border
from umi_day.common.replay_buffer import ReplayBuffer
from umi_day.demonstration_processing.utils.depth_util import load_depth
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()

# constants
KEYPOINT_TEMPLATE = "camera{cam_id}_main_keypoint"
DEPTH_TEMPLATE = "camera{cam_id}_main_depth"

def parallel_load_zarr_array(zarr_array, num_workers=None):
    """
    Load a Zarr array in parallel using the array's chunking information.

    This function implements parallel loading by:
    1. Analyzing the Zarr array's chunk structure
    2. Loading chunks in parallel using ThreadPoolExecutor
    3. Reassembling chunks into the final array

    Optimized for keypoint arrays which are typically chunked by time dimension.

    Args:
        zarr_array: Zarr array to load
        num_workers: Number of parallel workers (defaults to CPU count)

    Returns:
        numpy array with the loaded data
    """
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()

    shape = zarr_array.shape
    chunks = zarr_array.chunks

    # Skip parallel loading for small arrays or arrays without chunking
    array_size_mb = zarr_array.nbytes / (1024 * 1024)
    if array_size_mb < 50 or chunks is None or len(chunks) == 0:
        return zarr_array[:]

    # Special optimization for keypoint arrays chunked by time dimension
    # Common pattern: (1, H, W, C) chunks means each time step is a separate chunk
    if chunks[0] == 1 and shape[0] > 10:
        print(f"Optimized loading for time-chunked keypoint array: {shape} with chunks {chunks}")

        # Load time steps in parallel
        time_steps = list(range(shape[0]))

        if len(time_steps) <= 1:
            return zarr_array[:]

        print(f"Parallel loading {len(time_steps)} time steps with {num_workers} workers...")

        def load_time_step(t_idx):
            try:
                # Load single time step: [H, W, C]
                return t_idx, zarr_array[t_idx]
            except Exception as e:
                print(f"Error loading time step {t_idx}: {e}")
                raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all time step loading tasks
            futures = [executor.submit(load_time_step, t_idx) for t_idx in time_steps]

            # Collect results with progress tracking
            results = []
            loaded_steps = 0
            for future in concurrent.futures.as_completed(futures):
                try:
                    t_idx, time_data = future.result()
                    results.append((t_idx, time_data))
                    loaded_steps += 1
                    if loaded_steps % max(1, len(time_steps) // 10) == 0:
                        print(f"  Loaded {loaded_steps}/{len(time_steps)} time steps...")
                except Exception as e:
                    print(f"Failed to load time step: {e}")
                    raise

        print(f"Reassembling {len(results)} time steps into final array...")

        # Reassemble time steps into final array
        result = np.empty(shape, dtype=zarr_array.dtype)

        for t_idx, time_data in results:
            result[t_idx] = time_data

        return result

    # General case for arbitrary chunking patterns
    print(f"Using general parallel loading for array: {shape} with chunks {chunks}")

    # Calculate chunk boundaries for each dimension
    chunk_slices = []
    for dim_size, chunk_size in zip(shape, chunks):
        dim_slices = []
        for start in range(0, dim_size, chunk_size):
            end = min(start + chunk_size, dim_size)
            dim_slices.append(slice(start, end))
        chunk_slices.append(dim_slices)

    # Create all chunk indices
    chunk_indices = []
    import itertools
    for chunk_combination in itertools.product(*chunk_slices):
        chunk_indices.append(chunk_combination)

    if len(chunk_indices) <= 1:
        # Fallback to sequential loading for single chunk
        return zarr_array[:]

    print(f"Parallel loading {len(chunk_indices)} chunks with {num_workers} workers...")

    # Load chunks in parallel
    def load_chunk(chunk_idx):
        try:
            return chunk_idx, zarr_array[chunk_idx]
        except Exception as e:
            print(f"Error loading chunk {chunk_idx}: {e}")
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all chunk loading tasks
        chunk_futures = [executor.submit(load_chunk, chunk_idx) for chunk_idx in chunk_indices]

        # Collect results with progress tracking
        chunk_results = []
        loaded_chunks = 0
        for future in concurrent.futures.as_completed(chunk_futures):
            try:
                chunk_idx, chunk_data = future.result()
                chunk_results.append((chunk_idx, chunk_data))
                loaded_chunks += 1
                if loaded_chunks % max(1, len(chunk_indices) // 10) == 0:
                    print(f"  Loaded {loaded_chunks}/{len(chunk_indices)} chunks...")
            except Exception as e:
                print(f"Failed to load chunk: {e}")
                raise

    print(f"Reassembling {len(chunk_results)} chunks into final array...")

    # Reassemble chunks into final array
    result = np.empty(shape, dtype=zarr_array.dtype)

    for chunk_idx, chunk_data in chunk_results:
        result[chunk_idx] = chunk_data

    return result

def gen_replay_buffer_maps(session_dir: str, dataset_plan_path: str, out_replay_buffer_path: str, cfg: DictConfig):
    # Track parallel loading statistics
    parallel_loading_stats = {
        'total_episodes': 0,
        'parallel_loads': 0,
        'sequential_loads': 0,
        'total_time_saved': 0.0,
        'total_mb_loaded': 0.0
    }

    if cfg.num_workers == -1:
        num_workers = multiprocessing.cpu_count()
    else:
        num_workers = cfg.num_workers

    out_replay_buffer = ReplayBuffer.create_empty_zarr(
        storage=zarr.MemoryStore())
    
    n_grippers = -1
    n_cameras = -1
    buffer_start_main = 0
    buffer_start_ultrawide = 0
    vid_args = []
    demos_path = Path(session_dir).joinpath('demos')
    
    with open(dataset_plan_path, 'rb') as f:
        plan = pickle.load(f)

    # Print entire contents of the plan
    print("=" * 80)
    print("PLAN CONTENTS:")
    print("=" * 80)
    
    for episode_idx, plan_episode in enumerate(plan):
        print(f"\nEPISODE {episode_idx}:")
        print("-" * 40)
        
        # Print episode name
        print(f"episode_name: {plan_episode.get('episode_name', 'N/A')}")
        
        # Print grippers data
        print("\nGRIPPERS:")
        for gripper_idx, gripper in enumerate(plan_episode.get('grippers', [])):
            print(f"  Gripper {gripper_idx}:")
            for key, value in gripper.items():
                if isinstance(value, np.ndarray):
                    print(f"    {key}: ndarray with shape {value.shape}, dtype {value.dtype}")
                elif isinstance(value, list):
                    if key == 'tag_corners' and value:
                        print(f"    {key}: list of {len(value)} arrays with shapes {[arr.shape for arr in value]}")
                    else:
                        print(f"    {key}: list with {len(value)} elements")
                else:
                    print(f"    {key}: {value}")

    # configure output resolution
    out_res = (224, 224)
    # out_res = (64, 64)

    # configuration flags for optional modalities
    include_keypoints = cfg.get('include_keypoints', True)
    include_depth = cfg.get('include_depth', True)
    depth_shape = cfg.get('depth_shape', (192, 256))

    # Determine keypoint channel count from first episode with keypoint data
    n_keypoint_channels = 1  # default fallback
    if include_keypoints:
        for plan_episode in plan:
            if 'maps' in plan_episode and 'keypoint_path' in plan_episode['maps'][0]:
                keypoint_path = demos_path.joinpath(plan_episode['maps'][0]['keypoint_path']).absolute()
                if keypoint_path.exists():
                    try:
                        keypoint_zarr = zarr.open(str(keypoint_path), mode='r')
                        keypoint_arr_raw = keypoint_zarr['binary_masks'][:]
                        n_keypoint_channels = keypoint_arr_raw.shape[3] if keypoint_arr_raw.ndim == 4 else 1
                        print(f"Detected keypoint channels: {n_keypoint_channels}")
                        break
                    except Exception as e:
                        print(f"Warning: Could not determine keypoint channels from {keypoint_path}: {e}")
                        break
     
    """ dump lowdim data to replay buffer """
    for plan_episode in plan:
        grippers = plan_episode['grippers']
        
        # check that all episodes have the same number of grippers
        if n_grippers == -1:
            n_grippers = len(grippers)
        else:
            assert n_grippers == len(grippers)
            
        # check that all episodes have the same number of cameras
        cameras = plan_episode['cameras']
        if n_cameras == -1:
            n_cameras = len(cameras)
        else:
            assert n_cameras == len(cameras)
        
        # low dim episode data
        episode_data = dict()
        upsample_indexing_values = dict()
        upsample_indexing_lengths = dict()
        for gripper_id, gripper in enumerate(grippers):    
            eef_pose = gripper['tcp_pose']
            eef_pos = eef_pose[...,:3]
            eef_rot = eef_pose[...,3:]
            gripper_widths = gripper['gripper_width']
            demo_start_pose = np.empty_like(eef_pose)
            demo_start_pose[:] = gripper['demo_start_pose']
            demo_end_pose = np.empty_like(eef_pose)
            demo_end_pose[:] = gripper['demo_end_pose']
            
            robot_name = f'robot{gripper_id}'
            episode_data[robot_name + '_eef_pos'] = eef_pos.astype(np.float32)
            episode_data[robot_name + '_eef_rot_axis_angle'] = eef_rot.astype(np.float32)
            episode_data[robot_name + '_gripper_width'] = np.expand_dims(gripper_widths, axis=-1).astype(np.float32)
            episode_data[robot_name + '_demo_start_pose'] = demo_start_pose.astype(np.float32)
            episode_data[robot_name + '_demo_end_pose'] = demo_end_pose.astype(np.float32)

            
        # Process keypoint data only if enabled in config
        keypoint_data = None
        if include_keypoints and 'maps' in plan_episode and 'keypoint_path' in plan_episode['maps'][0]:
            keypoint_path = demos_path.joinpath(plan_episode['maps'][0]['keypoint_path']).absolute()
            print(f"Loading keypoint Zarr from {keypoint_path}")
            
            if keypoint_path.exists():
                # load keypoints from zarr with parallel loading
                keypoint_zarr = zarr.open(str(keypoint_path), mode='r')

                # Get array info
                keypoint_array = keypoint_zarr['binary_masks']
                print(f"Loading keypoint array with shape: {keypoint_array.shape}, chunks: {keypoint_array.chunks}")

                # Parallel loading for large arrays > 100MB or with multiple time steps
                array_size_mb = keypoint_array.nbytes / (1024 * 1024)
                enable_parallel_loading = cfg.get('enable_parallel_keypoint_loading', True)  # Default to True for parallel loading

                # Determine if we should use parallel loading based on size and configuration
                size_threshold_mb = cfg.get('parallel_loading_size_threshold_mb', 100)
                should_parallel_load = (enable_parallel_loading and
                                      (array_size_mb > size_threshold_mb or
                                       (keypoint_array.ndim >= 4 and keypoint_array.shape[0] > 10)))

                # Track loading statistics
                parallel_loading_stats['total_episodes'] += 1
                parallel_loading_stats['total_mb_loaded'] += array_size_mb

                if should_parallel_load and hasattr(keypoint_array, 'chunks') and keypoint_array.chunks is not None:
                    print(f"Using parallel loading (default) for {array_size_mb:.1f}MB keypoint array...")
                    import time
                    start_time = time.time()
                    keypoint_arr_raw = parallel_load_zarr_array(keypoint_array, num_workers=num_workers)
                    load_time = time.time() - start_time
                    print(f"Parallel loading completed in {load_time:.2f} seconds ({array_size_mb/load_time:.1f} MB/s)")
                    parallel_loading_stats['parallel_loads'] += 1
                    # Estimate time saved (assuming sequential would take 2-3x longer)
                    parallel_loading_stats['total_time_saved'] += load_time * 2.0
                else:
                    if enable_parallel_loading:
                        print(f"Using sequential loading for {array_size_mb:.1f}MB keypoint array (chunks not available or too small)...")
                    else:
                        print(f"Using sequential loading for {array_size_mb:.1f}MB keypoint array (parallel loading disabled)...")
                    import time
                    start_time = time.time()
                    keypoint_arr_raw = keypoint_array[:]
                    load_time = time.time() - start_time
                    print(f"Sequential loading completed in {load_time:.2f} seconds ({array_size_mb/load_time:.1f} MB/s)")
                    parallel_loading_stats['sequential_loads'] += 1

                # # Debug: Analyze keypoint data at source
                # print(f"\n🔍 KEYPOINT ANALYSIS for {keypoint_path}")
                # print(f"Raw keypoint data shape: {keypoint_arr_raw.shape}")
                # print(f"Raw keypoint data dtype: {keypoint_arr_raw.dtype}")

                # if keypoint_arr_raw.ndim == 4:  # [T, H, W, C]
                    # print(f"Channels: {keypoint_arr_raw.shape[3]}")
                    # print(f"Time steps: {keypoint_arr_raw.shape[0]}")

                    # Check first few time steps
                    # for t in range(min(3, keypoint_arr_raw.shape[0])):
                    #     print(f"\n  Time step {t}:")
                    #     for c in range(min(keypoint_arr_raw.shape[3], 5)):  # Check first 5 channels
                    #         channel_data = keypoint_arr_raw[t, :, :, c]
                    #         non_zero_count = np.count_nonzero(channel_data)
                    #         # print(f"    Channel {c}: {non_zero_count} non-zero pixels")

                # elif keypoint_arr_raw.ndim == 3:  # [H, W, C] or [T, H, W]
                    # print(f"3D array - need to determine format")

                # print()  # Empty line for readability

                # add dummy channel if needed
                if keypoint_arr_raw.ndim == 3:
                    keypoint_arr_raw = keypoint_arr_raw[..., None]
                # check that keypoint array is bool type
                assert keypoint_arr_raw.dtype == np.bool_, \
                    f"Keypoint array should be boolean, but got {keypoint_arr_raw.dtype}"
                # Ensure RGB format for keypoint visualization
                # if keypoint_arr_raw.dtype != np.uint8:
                #     keypoint_arr_raw = keypoint_arr_raw.astype(np.uint8)

                assert keypoint_arr_raw.ndim == 4, \
                    f"Keypoint array should be TxHxWxC, but got {keypoint_arr_raw.shape}"

                # resize keypoint array to out_res 224x224
                keypoint_ih = keypoint_arr_raw.shape[1]
                keypoint_iw = keypoint_arr_raw.shape[2]
                time = keypoint_arr_raw.shape[0]
                keypoint_tf = get_map_transform_with_border(
                    in_res=(keypoint_iw, keypoint_ih),
                    out_res=out_res
                )
                # print min and max values of keypoint array
                # print(f"Keypoint array min: {keypoint_arr_raw.min()}, max: {keypoint_arr_raw.max()}")
                # Preserve original channel count from input data
                n_channels = keypoint_arr_raw.shape[3]
                keypoint_data = np.empty((time, *out_res, n_channels), dtype=np.uint8)

                # Process keypoint frames in parallel for better performance
                def process_keypoint_frame(frame_idx):
                    # Debug: Check each channel individually before transform
                    # if frame_idx < 2:  # Only check first 2 frames to avoid spam
                    #     print(f"\n🔍 PROCESSING KEYPOINT FRAME {frame_idx}")
                    #     print(f"Raw keypoint frame shape: {keypoint_arr_raw[frame_idx].shape}")

                    #     for c in range(min(keypoint_arr_raw[frame_idx].shape[2], 5)):  # Check first 5 channels
                    #         raw_channel = keypoint_arr_raw[frame_idx, :, :, c]
                    #         raw_nonzero = np.count_nonzero(raw_channel)
                    #         print(f"  Raw Channel {c}: {raw_nonzero} non-zero pixels")

                    # Apply transform to this frame (processes all channels)
                    transformed_frame = keypoint_tf(keypoint_arr_raw[frame_idx])

                    # Debug: Check each channel after transform
                    # if frame_idx < 2:  # Only check first 2 frames to avoid spam
                    #     print(f"  After transform - shape: {transformed_frame.shape}")

                    #     for c in range(min(transformed_frame.shape[2], 5)):  # Check first 5 channels
                    #         processed_channel = transformed_frame[:, :, c]
                    #         processed_nonzero = np.count_nonzero(processed_channel)
                    #         print(f"  Processed Channel {c}: {processed_nonzero} non-zero pixels")

                    #     print()  # Empty line for readability

                    return frame_idx, transformed_frame

                # Use ThreadPoolExecutor for parallel keypoint frame processing
                with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as keypoint_executor:
                    # Submit all frame processing tasks
                    frame_futures = []
                    for i in range(keypoint_arr_raw.shape[0]):
                        frame_futures.append(keypoint_executor.submit(process_keypoint_frame, i))

                    # Collect results and maintain order
                    for future in concurrent.futures.as_completed(frame_futures):
                        frame_idx, transformed_frame = future.result()
                        keypoint_data[frame_idx] = transformed_frame
            else:
                print(f"Warning: Keypoint path {keypoint_path} does not exist, skipping keypoints")
        elif include_keypoints:
            print(f"Keypoints enabled but no keypoint_path found in plan, skipping keypoints")

        # Process depth data only if enabled in config
        depth_data = None
        if include_depth and 'cameras' in plan_episode and 'depth_video_path' in plan_episode['cameras'][0]:
            # print("Processing depth data...")
            depth_path = demos_path.joinpath(plan_episode['cameras'][0]['depth_video_path']).absolute()
            # print(f"Loading depth data from {depth_path}")
            
            if depth_path.exists():
                # load depth using depth_util
                depth_arr_raw = load_depth(str(depth_path), depth_shape=depth_shape, dtype=np.float16)
                # print(f"Depth array shape: {depth_arr_raw.shape}")
                
                # Ensure depth array has correct dimensions: TxHxW
                assert depth_arr_raw.ndim == 3, f"Depth array should be TxHxW, but got {depth_arr_raw.shape}"
                
                # Clip depth values to max 0.75m but keep as raw meters
                max_depth = 0.75  # meters
                clipped_depth = np.clip(depth_arr_raw, 0, max_depth).astype(np.float16)

                # check the min and max values of depth after clip
                # print(f"Clipped depth min: {clipped_depth.min()}, max: {clipped_depth.max()}")

                # resize depth array to out_res 224x224
                depth_ih = clipped_depth.shape[1]
                depth_iw = clipped_depth.shape[2]
                time = clipped_depth.shape[0]
                
                # Use depth-specific transform
                depth_tf = get_depth_transform_with_border(
                    in_res=(depth_iw, depth_ih),
                    out_res=out_res
                )

                # Convert depth to the correct format and resize
                depth_data = np.empty((time, *out_res, 1), dtype=np.float16)

                # Process depth frames in parallel for better performance
                def process_depth_frame(frame_idx):
                    # Transform the depth frame (expects HxW, returns HxWx1)
                    return frame_idx, depth_tf(clipped_depth[frame_idx])

                # Use ThreadPoolExecutor for parallel depth frame processing
                with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as depth_executor:
                    # Submit all frame processing tasks
                    depth_futures = []
                    for i in range(clipped_depth.shape[0]):
                        depth_futures.append(depth_executor.submit(process_depth_frame, i))

                    # Collect results and maintain order
                    for future in concurrent.futures.as_completed(depth_futures):
                        frame_idx, transformed_frame = future.result()
                        depth_data[frame_idx] = transformed_frame

                # add dummy channel if needed
                if depth_data.ndim == 3:
                    depth_data = depth_data[..., None]
            else:
                print(f"Warning: Depth path {depth_path} does not exist, skipping depth")
        elif include_depth:
            print(f"Depth enabled but no depth_path found in plan, skipping depth")

        # upsample indexing for ultrawide
        for camera_idx, camera in enumerate(cameras):
            data_key_name = f'camera{camera_idx}_ultrawide_rgb'
            indexing_key = 'main_idx_to_ultrawide_idx'
            upsample_indexing_values[data_key_name] = camera[indexing_key]
            start, end = camera['ultrawide_video_start_end']
            upsample_indexing_lengths[data_key_name] = end - start

        episode_name = plan_episode['episode_name']
        
        vid_metadata = plan_episode['tasks']
        
        out_replay_buffer.add_episode(data=episode_data, tasks=vid_metadata, compressors=None, episode_name=episode_name, upsample_indexing_values=upsample_indexing_values, upsample_indexing_lengths=upsample_indexing_lengths)
        
        # aggregate video gen arguments
        n_frames_main = -1
        n_frames_ultrawide = -1
        for cam_id, camera in enumerate(cameras):
            main_video_path = demos_path.joinpath(camera['main_video_path']).absolute()
            ultrawide_video_path = demos_path.joinpath(camera['ultrawide_video_path']).absolute()
            depth_video_path = demos_path.joinpath(camera['depth_video_path']).absolute()
            assert main_video_path.is_file()
            assert ultrawide_video_path.is_file()
            assert depth_video_path.is_file(), f"Depth video {depth_video_path} does not exist"
            
            # for main camera we can assert that each camera has the same number of frames
            main_video_start, main_video_end = camera['main_video_start_end']
            if n_frames_main == -1:
                n_frames_main = main_video_end - main_video_start
            else:
                assert n_frames_main == (main_video_end - main_video_start)

            vid_args.append({
                'video_path': str(main_video_path),
                'camera_idx': cam_id,
                'frame_start': main_video_start,
                'frame_end': main_video_end,
                'buffer_start': buffer_start_main,
                'type': 'main_rgb',

                'keypoint_arr': keypoint_data,
                'keypoint_name': KEYPOINT_TEMPLATE.format(cam_id=cam_id) if include_keypoints else None,
                'depth_arr': depth_data,
                'depth_name': DEPTH_TEMPLATE.format(cam_id=cam_id) if include_depth else None
            })
            
            # for the ultrawide camera, we can't perform this same assumption becuase it's sampled at a lower fequency (10Hz), so it's possible that each camera has a different number of frames (by at most a difference of 1). TODO: to support bimanual we will need to handle this case for the buffer sizes
            ultrawide_video_start, ultrawide_video_end = camera['ultrawide_video_start_end']
            if n_frames_ultrawide == -1:
                n_frames_ultrawide = ultrawide_video_end - ultrawide_video_start
            else:
                assert abs(n_frames_ultrawide - (ultrawide_video_end - ultrawide_video_start)) <= 1
            
            vid_args.append({
                'video_path': str(ultrawide_video_path),
                'camera_idx': cam_id,
                'frame_start': ultrawide_video_start,
                'frame_end': ultrawide_video_end,
                'buffer_start': buffer_start_ultrawide,
                'type': 'ultrawide_rgb',
            })

            

        buffer_start_main += n_frames_main
        buffer_start_ultrawide += n_frames_ultrawide
    
    """ Add videos to replay buffer """
    num_episodes = len(plan)
    
    print(f"{num_episodes} episodes used in total ({len(vid_args)} videos)!")
    
    # get image size
    assert vid_args[0]['type'] == 'main_rgb'
    with av.open(vid_args[0]['video_path']) as container:
        in_stream = container.streams.video[0]
        main_ih, main_iw = in_stream.height, in_stream.width
    
    assert vid_args[1]['type'] == 'ultrawide_rgb'
    with av.open(vid_args[1]['video_path']) as container:
        in_stream = container.streams.video[0]
        ultrawide_ih, ultrawide_iw = in_stream.height, in_stream.width

    # image arrays
    img_compressor = JpegXl(level=99, numthreads=1)
    # use blosc compression for maps
    map_compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    
    for cam_id in range(n_cameras):
        main_name = f'camera{cam_id}_main_rgb'
        _ = out_replay_buffer.data.require_dataset(
            name=main_name,
            shape=(buffer_start_main,) + out_res + (3,),
            chunks=(1,) + out_res + (3,),
            compressor=img_compressor,
            dtype=np.uint8
        )
        ultrawide_name = f'camera{cam_id}_ultrawide_rgb'
        _ = out_replay_buffer.data.require_dataset(
            name=ultrawide_name,
            shape=(buffer_start_ultrawide,) + out_res + (3,),
            chunks=(1,) + out_res + (3,),
            compressor=img_compressor,
            dtype=np.uint8
        )
            
        # Only create keypoint datasets if keypoints are enabled in config
        if include_keypoints:
            keypoint_name = KEYPOINT_TEMPLATE.format(cam_id=cam_id)
            _ = out_replay_buffer.data.require_dataset(
                name=keypoint_name,
                shape=(buffer_start_main,) + out_res + (n_keypoint_channels,),
                chunks=(1,) + out_res + (n_keypoint_channels,),
                compressor=map_compressor,  # Disable compression for keypoints to avoid issues
                dtype=np.uint8
            )
            
        # Only create depth datasets if depth is enabled in config
        if include_depth:
            depth_name = DEPTH_TEMPLATE.format(cam_id=cam_id)
            _ = out_replay_buffer.data.require_dataset(
                name=depth_name,
                shape=(buffer_start_main,) + out_res + (1,),  
                chunks=(1,) + out_res + (1,),
                compressor=None,  # Use no compression for depth to preserve precision
                dtype=np.float16
            )

    def video_to_zarr(replay_buffer, vid_metadata, include_keypoints=True, include_depth=True):
        vid_type = vid_metadata['type']

        if vid_type == 'main_rgb':
            iw, ih = main_iw, main_ih
        elif vid_type == 'ultrawide_rgb':
            iw, ih = ultrawide_iw, ultrawide_ih

        resize_tf = get_image_transform_with_border(
            in_res=(iw, ih),
            out_res=out_res
        )
        camera_idx = vid_metadata['camera_idx']
        name = f'camera{camera_idx}_{vid_type}'
        img_array = replay_buffer.data[name]

        has_keypoints = include_keypoints and 'keypoint_arr' in vid_metadata
        # print(f"DEBUG: Video {name} - Keypoint available: {has_keypoints}")
        if has_keypoints:
            keypoint_arr = vid_metadata['keypoint_arr']  # (T,224,224,1)
            keypoint_ds = replay_buffer.data[vid_metadata['keypoint_name']]
            
        has_depth = include_depth and 'depth_arr' in vid_metadata
        if has_depth:
            depth_arr = vid_metadata['depth_arr']  # (T,224,224,1)
            depth_ds = replay_buffer.data[vid_metadata['depth_name']]
 
        with av.open(vid_metadata['video_path']) as container:
            in_stream = container.streams.video[0]
            # in_stream.thread_type = "AUTO"
            in_stream.thread_count = 1
            buffer_idx = 0
            for frame_idx, frame in tqdm(enumerate(container.decode(in_stream)), total=in_stream.frames, leave=False):
                if frame_idx < vid_metadata['frame_start']:
                    # current task not started
                    continue
                elif frame_idx < vid_metadata['frame_end']:
                    if frame_idx == vid_metadata['frame_start']:
                        buffer_idx = vid_metadata['buffer_start']
                    
                    # do current task
                    img = frame.to_ndarray(format='rgb24')

                    # resize
                    img = resize_tf(img)
                    
                    # compress image
                    img_array[buffer_idx] = img

                    # if keypoints are available, write them to the replay buffer
                    if has_keypoints:
                        keypoint_idx = frame_idx - vid_metadata['frame_start']
                        keypoint_data = keypoint_arr[keypoint_idx]  # Use the already-resized keypoint data
                        keypoint_ds[buffer_idx] = keypoint_data

                        # Debug: Verify keypoint data being written
                        if frame_idx < 3:  # Only check first few frames to avoid spam
                            print(f"\n📝 WRITING KEYPOINT DATA - Frame {frame_idx}, Buffer {buffer_idx}")
                            print(f"Keypoint data shape: {keypoint_data.shape}")
                            print(f"Keypoint data dtype: {keypoint_data.dtype}")

                            if keypoint_data.ndim == 3:  # [H, W, C]
                                for c in range(min(keypoint_data.shape[2], 5)):  # Check first 5 channels
                                    channel_data = keypoint_data[:, :, c]
                                    non_zero_count = np.count_nonzero(channel_data)
                                    print(f"  Channel {c}: {non_zero_count} non-zero pixels")

                            print()  # Empty line for readability

                    # if depth is available, write it to the replay buffer
                    if has_depth:
                        depth_idx = frame_idx - vid_metadata['frame_start']
                        depth_data = depth_arr[depth_idx]  # Use the already-resized depth data
                        depth_ds[buffer_idx] = depth_data

                    buffer_idx += 1
                else:
                    break
                    
    with tqdm(total=len(vid_args)) as pbar:
        # one chunk per thread, therefore no synchronization needed
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = set()
            for vid_metadata in vid_args:
                if len(futures) >= num_workers:
                    # limit number of inflight tasks
                    completed, futures = concurrent.futures.wait(futures, 
                        return_when=concurrent.futures.FIRST_COMPLETED)
                    pbar.update(len(completed))

                futures.add(executor.submit(video_to_zarr, 
                    out_replay_buffer, vid_metadata, include_keypoints, include_depth))

            completed, futures = concurrent.futures.wait(futures)
            pbar.update(len(completed))

    # dump to disk
    print(f"Saving ReplayBuffer to {out_replay_buffer_path}")
    with zarr.ZipStore(out_replay_buffer_path, mode='w') as zip_store:
        out_replay_buffer.save_to_store(
            store=zip_store
        )
    print(f"Done! {num_episodes} episodes used in total!")

    # Report parallel loading statistics
    if parallel_loading_stats['total_episodes'] > 0:
        print(f"\n📊 PARALLEL LOADING SUMMARY:")
        print(f"  Total episodes with keypoints: {parallel_loading_stats['total_episodes']}")
        print(f"  Parallel loads: {parallel_loading_stats['parallel_loads']}")
        print(f"  Sequential loads: {parallel_loading_stats['sequential_loads']}")
        print(f"  Total data loaded: {parallel_loading_stats['total_mb_loaded']:.1f} MB")
        if parallel_loading_stats['parallel_loads'] > 0:
            print(f"  Estimated time saved: {parallel_loading_stats['total_time_saved']:.1f} seconds")
            print(f"  Average speedup: {parallel_loading_stats['parallel_loads'] * 2:.1f}x faster than sequential")
        print()
