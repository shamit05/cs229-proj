import copy
from typing import Dict, Optional

import os
from datetime import datetime
import pathlib
import numpy as np
import torch
import zarr
from threadpoolctl import threadpool_limits
from tqdm import trange, tqdm
from filelock import FileLock
import shutil
from typing import Callable, List
import torch.nn.functional as F

from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
from diffusion_policy.common.normalize_util import (
    array_to_stats, concatenate_normalizer, get_identity_normalizer_from_stat,
    get_image_identity_normalizer, get_range_normalizer_from_stat,
    get_image_range_normalizer)
from diffusion_policy.common.pose_repr_util import convert_pose_mat_rep
from diffusion_policy.common.pytorch_util import dict_apply
from umi_day.common.replay_buffer import ReplayBuffer
from umi_day.train_network.common.sampler import get_val_mask
from umi_day.train_network.common.sampler import SequenceSampler
from diffusion_policy.dataset.base_dataset import BaseDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer
from umi.common.pose_util import pose_to_mat, mat_to_pose10d
from ..model.language.language_embedding import LanguageEmbedding
from umi_day.train_network.common.augmentation import ImageAugmentation
from umi_day.train_network.dataset.umi_task_dataset import UmiTaskDataset

register_codecs()

class UmiAffordanceTaskDataset(UmiTaskDataset):
    """
    Extended dataset class for affordance-based training with depth and affordance maps.
    Extends UmiTaskDataset to include depth and affordance processing capabilities.
    """
    
    def _upsample_affordance_maps(self, affordance_data: np.ndarray, target_size: tuple = (224, 224)) -> np.ndarray:
        """
        Upsample affordance maps from current resolution to target resolution.

        Args:
            affordance_data: numpy array of shape (N, H, W) or (N, H, W, C)
            target_size: tuple (H, W) for target resolution, default (224, 224)

        Returns:
            upsampled_data: numpy array of shape (N, target_H, target_W, C)
        """
        # Ensure we have the right dimensions
        if len(affordance_data.shape) == 3:
            # Shape is (N, H, W), add channel dimension
            affordance_data = np.expand_dims(affordance_data, axis=-1)  # (N, H, W, 1)

        # Shape should now be (N, H, W, C)
        if len(affordance_data.shape) != 4:
            raise ValueError(f"Unexpected affordance data shape: {affordance_data.shape}")

        N, current_h, current_w, C = affordance_data.shape

        # Check if already at target resolution
        if (current_h, current_w) == target_size:
            return affordance_data
        elif (current_h, current_w) == (224, 224):
            # Common case - maps are already 224x224
            return affordance_data

        # Convert to torch tensor and transpose to channel-first for interpolation
        # From [N, H, W, C] to [N, C, H, W]
        affordance_tensor = torch.from_numpy(affordance_data).float().permute(0, 3, 1, 2)

        # Use bilinear interpolation for upsampling
        upsampled_tensor = F.interpolate(
            affordance_tensor,
            size=target_size,
            mode='bilinear',
            align_corners=False
        )

        # Convert back to numpy and transpose to channel-last
        # From [N, C, target_H, target_W] to [N, target_H, target_W, C]
        upsampled_data = upsampled_tensor.permute(0, 2, 3, 1).numpy()

        return upsampled_data

    def __init__(self,
        shape_meta: dict,
        dataset_path: str,
        language_embedding: LanguageEmbedding,
        cache_dir: Optional[str]=None,
        pose_repr: dict={},
        action_padding: bool=False,
        temporally_independent_normalization: bool=False,
        seed: int=42,
        val_ratio: float=0.0,
        max_duration: Optional[float]=None,
        include_labels: bool=False,
        sample_type: str='episode',
        max_segments: int=-1,
        affordance_path: Optional[str]=None
    ):
        # Load replay buffer first to check available keys
        if cache_dir is None:
            # load into memory store
            with zarr.ZipStore(dataset_path, mode='r') as zip_store:
                replay_buffer = ReplayBuffer.copy_from_store(
                    src_store=zip_store, 
                    store=zarr.MemoryStore()
                )
        else:
            # TODO: refactor into a stand alone function?
            # determine path name
            mod_time = os.path.getmtime(dataset_path)
            stamp = datetime.fromtimestamp(mod_time).isoformat()
            stem_name = os.path.basename(dataset_path).split('.')[0]
            cache_name = '_'.join([stem_name, stamp])
            cache_dir = pathlib.Path(os.path.expanduser(cache_dir))
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir.joinpath(cache_name + '.zarr.mdb')
            lock_path = cache_dir.joinpath(cache_name + '.lock')
            
            # load cached file
            print('Acquiring lock on cache.')
            with FileLock(lock_path):
                # cache does not exist
                if not cache_path.exists():
                    try:
                        with zarr.LMDBStore(str(cache_path), 
                            writemap=True, metasync=False, sync=False, map_async=True, lock=False
                            ) as lmdb_store:
                            with zarr.ZipStore(dataset_path, mode='r') as zip_store:
                                ReplayBuffer.copy_from_store(
                                    src_store=zip_store, 
                                    store=lmdb_store
                                )
                    except Exception as e:
                        # clean up on failure
                        shutil.rmtree(cache_path)
                        raise e
                
                # load from cache
                replay_buffer = ReplayBuffer.copy_from_store(
                    src_store=zarr.LMDBStore(str(cache_path), lock=False),
                    store=zarr.MemoryStore()
                )
        
        # Load affordance maps into the replay buffer structure
        if affordance_path is not None and os.path.exists(affordance_path):
            print(f"Loading affordance maps from {affordance_path}")
            
            # Load affordance maps zarr file
            if affordance_path.endswith('.zarr.zip'):
                with zarr.ZipStore(affordance_path, mode='r') as affordance_store:
                    affordance_root = zarr.group(store=affordance_store)
                    
                    if 'affordance_maps' in affordance_root:
                        affordance_data = affordance_root['affordance_maps'][:]
                        
                        # Upsample and keep in channel-first format to avoid unnecessary transposes
                        upsampled_affordance = self._upsample_affordance_maps(affordance_data)
                        affordance_for_storage = upsampled_affordance  # Keep as [N, C, H, W]
                        
                        # Add to replay buffer's data group
                        affordance_key = 'camera0_main_affordance'
                        if affordance_key not in replay_buffer.data:
                            replay_buffer.data.create_dataset(
                                affordance_key,
                                data=affordance_for_storage,
                                chunks=True,
                                compressor=zarr.Blosc(cname='lz4', clevel=5)
                            )
                        
                        print(f"Loaded and upsampled affordance maps: {affordance_data.shape} -> {affordance_for_storage.shape}")
                    else:
                        print("Warning: No affordance_maps found in file")
            else:
                print(f"Warning: Unsupported affordance maps format: {affordance_path}")
        
        # Now initialize parent with the updated replay buffer and shape_meta
        super().__init__(
            shape_meta=shape_meta,
            dataset_path=dataset_path,  # This won't be used since we already loaded
            language_embedding=language_embedding,
            cache_dir=cache_dir,
            pose_repr=pose_repr,
            action_padding=action_padding,
            temporally_independent_normalization=temporally_independent_normalization,
            seed=seed,
            val_ratio=val_ratio,
            max_duration=max_duration,
            include_labels=include_labels,
            sample_type=sample_type,
            max_segments=max_segments
        )
        
        # Override the replay buffer with our augmented one
        self.replay_buffer = replay_buffer

        # Identify affordance keys from shape_meta
        self.affordance_keys = []

        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'affordance':
                self.affordance_keys.append(key)

        # Update sampler keys - keep RGB and affordance separate for processing
        # Only include RGB keys if they exist in the shape_meta
        rgb_keys = [k for k in self.rgb_keys if k in obs_shape_meta and k not in self.affordance_keys]
        self.rgb_keys = rgb_keys  # Keep RGB-only keys
        self.all_image_keys = self.rgb_keys + self.affordance_keys  # For sampler to load both
        self.sampler = SequenceSampler(
            shape_meta=shape_meta,
            replay_buffer=self.replay_buffer,
            rgb_keys=self.all_image_keys,  # Sampler loads both RGB and affordance
            lowdim_keys=self.sampler_lowdim_keys,
            key_horizon=self.key_horizon,
            key_latency_steps=self.key_latency_steps,
            key_down_sample_steps=self.key_down_sample_steps,
            mask=self.train_mask,
            action_padding=self.action_padding,
            max_duration=self.max_duration,
            sample_type=self.sample_type,
            labels_keys=self.labels_keys,
            max_segments=self.max_segments
        )
    
    def get_validation_dataset(self):
        val_set = super().get_validation_dataset()
        val_set.rgb_keys = self.rgb_keys
        val_set.affordance_keys = self.affordance_keys
        val_set.sampler = SequenceSampler(
            shape_meta=self.shape_meta,
            replay_buffer=self.replay_buffer,
            rgb_keys=self.all_image_keys,  # Sampler loads both
            lowdim_keys=self.sampler_lowdim_keys,
            key_horizon=self.key_horizon,
            key_latency_steps=self.key_latency_steps,
            key_down_sample_steps=self.key_down_sample_steps,
            mask=self.val_mask,
            action_padding=self.action_padding,
            max_duration=self.max_duration,
            sample_type=self.sample_type,
            labels_keys=self.labels_keys,
            max_segments=self.max_segments
        )

        val_set.is_training_dataset = False
        val_set.orig_replay_buffer = self.orig_replay_buffer
        val_set.all_image_keys = self.all_image_keys
        return val_set

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if not self.threadpool_limits_is_applied:
            threadpool_limits(1)
            self.threadpool_limits_is_applied = True
        data = self.sampler.sample_sequence(idx)

        obs_dict = dict()
        for key in self.rgb_keys:
            if not key in data:
                continue
            # move channel last to channel first
            # T,H,W,C
            # convert uint8 image to float32
            obs_dict[key] = np.moveaxis(data[key], -1, 1).astype(np.float32) / 255.
            # T,C,H,W
            del data[key]

        # Process affordance keys separately (already in [0,1], just convert to float32)
        for key in self.affordance_keys:
            if key not in data:
                continue
            # Affordance maps: T,H,W,C -> T,C,H,W, already in [0,1] range
            affordance_before_processing = data[key]
            obs_dict[key] = np.moveaxis(data[key], -1, 1).astype(np.float32)
            del data[key]
            # Print out the range of values of the incoming affordance maps
            # print(f"Affordance map {key} - Shape: {affordance_before_processing.shape}, Value range: [{affordance_before_processing.min():.4f}, {affordance_before_processing.max():.4f}], Mean: {affordance_before_processing.mean():.4f}, Std: {affordance_before_processing.std():.4f}")

        for key in self.sampler_lowdim_keys:
            obs_dict[key] = data[key].astype(np.float32)
            del data[key]

        # language encoding
        for key in self.language_keys:
            language_embedding = self.language_key_to_embedding[key]
            if key == 'task_language':
                batch_language_embedding = language_embedding[data['task_idx']]
            else:
                raise NotImplementedError(f'language key `{key}` not supported')
            batch_language_embedding = np.expand_dims(batch_language_embedding, axis=0) # (D) -> (horizon=1, D)
            obs_dict[key] = batch_language_embedding

        # generate relative pose between two ees
        for robot_id in range(self.num_robot):
            # convert pose to mat
            pose_mat = pose_to_mat(np.concatenate([
                obs_dict[f'robot{robot_id}_eef_pos'],
                obs_dict[f'robot{robot_id}_eef_rot_axis_angle']
            ], axis=-1))
            for other_robot_id in range(self.num_robot):
                if robot_id == other_robot_id:
                    continue
                if not f'robot{robot_id}_eef_pos_wrt{other_robot_id}' in self.lowdim_keys:
                    continue
                other_pose_mat = pose_to_mat(np.concatenate([
                    obs_dict[f'robot{other_robot_id}_eef_pos'],
                    obs_dict[f'robot{other_robot_id}_eef_rot_axis_angle']
                ], axis=-1))
                rel_obs_pose_mat = convert_pose_mat_rep(
                    pose_mat,
                    base_pose_mat=other_pose_mat[-1],
                    pose_rep='relative',
                    backward=False)
                rel_obs_pose = mat_to_pose10d(rel_obs_pose_mat)
                obs_dict[f'robot{robot_id}_eef_pos_wrt{other_robot_id}'] = rel_obs_pose[:,:3]
                obs_dict[f'robot{robot_id}_eef_rot_axis_angle_wrt{other_robot_id}'] = rel_obs_pose[:,3:]

        # generate relative pose with respect to episode or task start
        for robot_id in range(self.num_robot):
            # HACK: add noise to episode start pose
            if (f'robot{other_robot_id}_eef_pos_wrt_start' not in self.shape_meta['obs']) and \
                (f'robot{other_robot_id}_eef_rot_axis_angle_wrt_start' not in self.shape_meta['obs']):
                continue

            # convert pose to mat
            pose_mat = pose_to_mat(np.concatenate([
                obs_dict[f'robot{robot_id}_eef_pos'],
                obs_dict[f'robot{robot_id}_eef_rot_axis_angle']
            ], axis=-1))

            # get start pose for the start of the episode/task
            if self.sample_type == 'episode':
                start_pose = obs_dict[f'robot{robot_id}_demo_start_pose'][0]
            elif self.sample_type == 'task':
                task_idx = data['task_idx']
                task_data_start_idx = self.replay_buffer.task_data_ends[task_idx] - self.replay_buffer.task_lengths[task_idx]
                start_pos = self.replay_buffer[f'robot{robot_id}_eef_pos'][task_data_start_idx]
                start_rot_axis_angle = self.replay_buffer[f'robot{robot_id}_eef_rot_axis_angle'][task_data_start_idx]
                start_pose = np.concatenate([start_pos, start_rot_axis_angle])
            # HACK: add noise to episode start pose
            start_pose += np.random.normal(scale=[0.05,0.05,0.05,0.05,0.05,0.05],size=start_pose.shape)
            start_pose_mat = pose_to_mat(start_pose)
            rel_obs_pose_mat = convert_pose_mat_rep(
                pose_mat,
                base_pose_mat=start_pose_mat,
                pose_rep='relative',
                backward=False)

            rel_obs_pose = mat_to_pose10d(rel_obs_pose_mat)
            # HACK: add noise to episode start pose
            obs_dict[f'robot{robot_id}_eef_rot_axis_angle_wrt_start'] = rel_obs_pose[:,3:]

        del_keys = list()
        for key in obs_dict:
            if key.endswith('_demo_start_pose') or key.endswith('_demo_end_pose'):
                del_keys.append(key)
        for key in del_keys:
            del obs_dict[key]

        # compute action and eef pose in requested (likely relative) representation (starting from absolute)
        actions = list()
        for robot_id in range(self.num_robot):
            # convert pose to mat
            pose_mat = pose_to_mat(np.concatenate([
                obs_dict[f'robot{robot_id}_eef_pos'],
                obs_dict[f'robot{robot_id}_eef_rot_axis_angle']
            ], axis=-1))
            action_mat = pose_to_mat(data['action'][...,7 * robot_id: 7 * robot_id + 6])

            # solve relative obs
            obs_pose_mat = convert_pose_mat_rep(
                pose_mat,
                base_pose_mat=pose_mat[-1],
                pose_rep=self.obs_pose_repr,
                backward=False)
            action_pose_mat = convert_pose_mat_rep(
                action_mat,
                base_pose_mat=pose_mat[-1],
                pose_rep=self.obs_pose_repr,
                backward=False)

            # convert pose to pos + rot6d representation
            obs_pose = mat_to_pose10d(obs_pose_mat)
            action_pose = mat_to_pose10d(action_pose_mat)

            action_gripper = data['action'][..., 7 * robot_id + 6: 7 * robot_id + 7]
            actions.append(np.concatenate([action_pose, action_gripper], axis=-1))

            # generate data
            obs_dict[f'robot{robot_id}_eef_pos'] = obs_pose[:,:3]
            obs_dict[f'robot{robot_id}_eef_rot_axis_angle'] = obs_pose[:,3:]

        data['action'] = np.concatenate(actions, axis=-1)

        # additional metadata for debugging
        metadata = {
            'episode_idx': torch.tensor(data['episode_idx'], dtype=torch.int64)
        }

        # add task_idx if using task sampling
        if self.sample_type == 'task':
            metadata['task_idx'] = torch.tensor(data['task_idx'], dtype=torch.int64)

        torch_data = {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(data['action'].astype(np.float32)),
            'metadata': metadata
        }

        if self.include_labels:
            torch_data['labels'] = dict_apply(data['labels'], torch.from_numpy)

        return torch_data

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = super().get_normalizer(**kwargs)

        # Use identity normalization for affordance (already normalized before loading)
        for key in self.affordance_keys:
            normalizer[key] = get_image_identity_normalizer()

        return normalizer
