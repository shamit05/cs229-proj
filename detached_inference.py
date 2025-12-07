# From https://github.com/real-stanford/detached-umi-policy

import sys
import os
import time
import zarr
import click
import numpy as np
import torch
import dill
import hydra
import zmq
import traceback
import subprocess
import multiprocessing as mp
import queue
import cv2
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List

from umi_day.common import import_umi_source

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from umi_day.train_network.model.progression_net import ProgressionNet
from umi.real_world.real_inference_util import get_real_obs_resolution, get_real_umi_action
from diffusion_policy.common.pytorch_util import dict_apply
import omegaconf
from umi_day.deployment.affordance_inference_server import AffordanceInferenceNode as _AffordanceModel
from umi_day.deployment.arx.peripherals.affordance_visualizer import AffordanceVisualizerProcess
from umi_day.train_network.common.affordance_utils import (
    load_checkpoint_with_wandb_fallback,
    extract_model_state_dict,
    get_input_channels,
    normalize_inputs
)
from umi_day.train_network.model.vision.simple_multi_primitive_unet import SimpleMultiPrimitiveUnet
from umi_day.train_network.model.vision.dinov3_dense_predictor_transformer import DinoV3DensePredictorTransformer
from umi_day.train_network.model.vision.multi_primitive_unet import MultiPrimitiveUnet

def echo_exception():
    exc_type, exc_value, exc_traceback = sys.exc_info()
    # Extract unformatted traceback
    tb_lines = traceback.format_exception(exc_type, exc_value, exc_traceback)
    # Print line of code where the exception occurred

    return "".join(tb_lines)
class BaseInferenceNode(ABC):
    """Reusable ZMQ REP server skeleton."""

    def __init__(self, service_name: str, ip: str, port: int):
        self.service_name = service_name
        self.ip = ip
        self.port = port

    def _log(self, message: str):
        print(f"[{self.service_name}] {message}")

    @abstractmethod
    def handle_request(self, payload: Any) -> Any:
        """Process incoming payload and return response."""

    def run_node(self):
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.bind(f"tcp://{self.ip}:{self.port}")
        self._log(f"{self.__class__.__name__} is listening on {self.ip}:{self.port}")
        while True:
            payload = socket.recv_pyobj()
            try:
                result = self.handle_request(payload)
            except Exception:
                err_str = echo_exception()
                self._log(f"Error: {err_str}")
                result = err_str
            send_start_time = time.monotonic()
            socket.send_pyobj(result)
            send_time = time.monotonic() - send_start_time
            self._log(f"Send time: {send_time:.3f} s")


class PolicyInferenceNode(BaseInferenceNode):
    def __init__(self, ckpt_path: str, ip: str, port: int, device: str):
        self.ckpt_path = ckpt_path
        if not self.ckpt_path.endswith('.ckpt'):
            self.ckpt_path = os.path.join(self.ckpt_path, 'checkpoints', 'latest.ckpt')
        payload = torch.load(open(self.ckpt_path, 'rb'), map_location='cpu', pickle_module=dill)
        self.cfg = payload['cfg']
        # export cfg to yaml
        cfg_path = self.ckpt_path.replace('.ckpt', '.yaml')
        with open(cfg_path, 'w') as f:
            f.write(omegaconf.OmegaConf.to_yaml(self.cfg))
            print(f"[policy] Exported config to {cfg_path}")
        print(f"[policy] Loading configure: {self.cfg.name}, workspace: {self.cfg._target_}, policy: {self.cfg.model._target_}, model_name: {self.cfg.model.obs_encoder.model_name}")
        self.obs_res = get_real_obs_resolution(self.cfg.task.shape_meta)
        self.get_class_start_time = time.monotonic()

        cls = hydra.utils.get_class(self.cfg._target_)
        self.workspace = cls(self.cfg)
        self.workspace: BaseWorkspace
        self.workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        self.policy:BaseImagePolicy = self.workspace.model
        if self.cfg.training.use_ema:
            self.policy = self.workspace.ema_model
            print("[policy] Using EMA model")
        self.policy.num_inference_steps = 16 # we always want it to predict 16 steps regardless of what was done in training
        
        obs_pose_rep = self.cfg.task.pose_repr.obs_pose_repr
        action_pose_repr = self.cfg.task.pose_repr.action_pose_repr
        print('[policy] obs_pose_rep', obs_pose_rep)
        print('[policy] action_pose_repr', action_pose_repr)
        
        self.device = torch.device(device)
        self.policy.eval().to(self.device)
        self.policy.reset()
        super().__init__('policy', ip, port)

    def predict_action(self, obs_dict_np: dict):
        print("[JACK DEBUG (predict_action)] detached_inference.py: obs_dict_np:")
        print(f"obs_dict_np keys: {obs_dict_np.keys()}")
        print(obs_dict_np)
        print(f"camera0_main_rgb shape:")
        print(obs_dict_np["camera0_main_rgb"].shape) # This ends up being 2x3x224x224   
        
        with torch.no_grad():
            obs_dict = dict_apply(obs_dict_np, 
                lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))
            result = self.policy.predict_action(obs_dict)
            action = result['action_pred'][0].detach().to('cpu').numpy()
            del result
            del obs_dict
        return action

    def handle_request(self, obs_dict_np: dict):
        start_time = time.monotonic()
        action = self.predict_action(obs_dict_np)
        self._log(f'Inference time: {time.monotonic() - start_time:.3f} s')
        return action


class ProgressionInferenceNode(BaseInferenceNode):
    def __init__(self, ckpt_path: str, ip: str, port: int, device: str):
        self.ckpt_path = ckpt_path
        if not self.ckpt_path.endswith('.ckpt'):
            self.ckpt_path = os.path.join(self.ckpt_path, 'checkpoints', 'latest.ckpt')
        payload = torch.load(open(self.ckpt_path, 'rb'), map_location='cpu', pickle_module=dill)
        self.cfg = payload['cfg']
        # export cfg to yaml
        cfg_path = self.ckpt_path.replace('.ckpt', '.yaml')
        with open(cfg_path, 'w') as f:
            f.write(omegaconf.OmegaConf.to_yaml(self.cfg))
            print(f"[progression] Exported config to {cfg_path}")
        print(f"[progression] Loading configure: {self.cfg.name}, workspace: {self.cfg._target_}, model: {self.cfg.model._target_}, model_name: {self.cfg.model.obs_encoder.model_name}")
        self.obs_res = get_real_obs_resolution(self.cfg.task.shape_meta)
        self.get_class_start_time = time.monotonic()

        cls = hydra.utils.get_class(self.cfg._target_)
        self.workspace = cls(self.cfg)
        self.workspace: BaseWorkspace
        self.workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        self.model:ProgressionNet = self.workspace.model
        if self.cfg.training.use_ema:
            self.model = self.workspace.ema_model
            print("[progression] Using EMA model")
        
        obs_pose_rep = self.cfg.task.pose_repr.obs_pose_repr
        action_pose_repr = self.cfg.task.pose_repr.action_pose_repr
        print('[progression] obs_pose_rep', obs_pose_rep)
        print('[progression] action_pose_repr', action_pose_repr)
        
        self.device = torch.device(device)
        self.model.eval().to(self.device)
        super().__init__('progression', ip, port)

    def predict_progression(self, obs_dict_np: dict):
        with torch.no_grad():
            obs_dict = dict_apply(obs_dict_np, 
                lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))
            obs_dict = {'obs': obs_dict}
            result = self.model(obs_dict)
            progression = result.detach().to('cpu').numpy()
            del result
            del obs_dict
        return progression

    def handle_request(self, obs_dict_np: dict):
        start_time = time.monotonic()
        progression = self.predict_progression(obs_dict_np)
        self._log(f'Inference time: {time.monotonic() - start_time:.3f} s')
        return progression


class AffordanceInferenceNode(BaseInferenceNode):
    """
    Standalone affordance inference node for testing.
    Receives obs_dict_np with camera0_main_rgb, extracts the current frame,
    combines with goal frame from video, and returns affordance maps.
    """

    def __init__(
        self,
        affordance_checkpoint_path: str,
        goal_video_path: str,
        ip: str,
        port: int,
        device: str,
        affordance_input_type: str = 'rgb',
        affordance_num_primitives: int = 2,
        affordance_model_type: str = 'simple',
        affordance_dinov3_model: Optional[str] = None,
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
    ):
        # Load affordance model
        self.affordance_model = _AffordanceModel(
            checkpoint_path=affordance_checkpoint_path,
            ip=ip,
            port=port,
            device=device,
            input_type=affordance_input_type,
            num_primitives=affordance_num_primitives,
            model_type=affordance_model_type,
            dinov3_model=affordance_dinov3_model,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
        )
        super().__init__('affordance-test', ip, port)
        
        # Load goal frame from video
        self._goal_frame = self._load_goal_frame(goal_video_path)
        if self._goal_frame is None:
            raise RuntimeError(f"Failed to load last frame from goal video: {goal_video_path}")
        self._log(f"Loaded goal frame from last frame of {goal_video_path}")
        
        # Setup frames directory
        self.frames_dir = '/home/jgoler/frames'
        os.makedirs(self.frames_dir, exist_ok=True)
        self.frame_counter = 0
        self._last_affordance_result = None  # Store last result for GUI access

    def _load_goal_frame(self, video_path: str) -> Optional[np.ndarray]:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Goal video not found: {video_path}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open goal video: {video_path}")
        last_frame: Optional[np.ndarray] = None
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                last_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
        return last_frame

    def predict_affordance(self, obs_dict_np: dict) -> dict:
        """
        Extract current_rgb from obs_dict_np['camera0_main_rgb'] and run affordance inference.
        
        Args:
            obs_dict_np: Observation dict containing 'camera0_main_rgb' with shape (T, C, H, W)
        
        Returns:
            Dictionary with affordance_maps, affordance_logits, num_primitives
        """
        if 'camera0_main_rgb' not in obs_dict_np:
            raise ValueError("obs_dict_np must contain 'camera0_main_rgb'")
        
        # Extract camera0_main_rgb: shape is (T, C, H, W), e.g., (2, 3, 224, 224)
        camera_rgb = obs_dict_np['camera0_main_rgb']
        
        # Take the last (most recent) frame and convert from (C, H, W) to (H, W, C)
        current_rgb = camera_rgb[0].transpose(1, 2, 0)  # (H, W, C)
        
        # Normalize if needed (assuming values are in [0, 1] or [0, 255])
        if current_rgb.max() <= 1.0:
            current_rgb = (current_rgb * 255).astype(np.uint8)
        else:
            current_rgb = current_rgb.astype(np.uint8)
        
        # Get goal frame (resizing to model's expected input size will be handled by preprocess_input)
        goal_rgb = self._goal_frame.copy()
        
        # Run affordance inference
        # Note: preprocess_input will resize both images to the model's expected input size
        # if they differ, so we don't need to resize them here
        affordance_result = self.affordance_model.predict_affordance({
            'current_rgb': current_rgb,
            'goal_rgb': goal_rgb,
        })
        
        # Debug: check what we got back
        self._log(f"Affordance result keys: {list(affordance_result.keys())}")
        if 'affordance_maps' in affordance_result:
            self._log(f"affordance_maps type: {type(affordance_result['affordance_maps'])}, shape: {getattr(affordance_result['affordance_maps'], 'shape', 'no shape attr')}")
        
        # Save images to frames directory with unique filenames
        save_start = time.monotonic()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        frame_prefix = f"frame_{self.frame_counter:06d}_{timestamp}"
        self.frame_counter += 1
        
        # Save camera0_main_rgb (current_rgb)
        current_bgr = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2BGR)
        camera_path = os.path.join(self.frames_dir, f"{frame_prefix}_camera0_main_rgb.png")
        cv2.imwrite(camera_path, current_bgr)
        
        # Save goal image (only once, reuse same filename)
        if not hasattr(self, '_goal_saved'):
            goal_bgr = cv2.cvtColor(goal_rgb, cv2.COLOR_RGB2BGR)
            goal_path = os.path.join(self.frames_dir, "goal_image.png")
            cv2.imwrite(goal_path, goal_bgr)
            self._goal_saved = True
        
        # Save affordance maps (each primitive separately to show full gradient)
        affordance_maps = affordance_result['affordance_maps']  # (num_primitives, H, W)
        # Ensure it's a numpy array
        if not isinstance(affordance_maps, np.ndarray):
            affordance_maps = np.array(affordance_maps)
        num_primitives = affordance_maps.shape[0]
        
        # Save each primitive map separately with colormap applied (heatmap gradient)
        for i in range(num_primitives):
            affordance_map = affordance_maps[i]  # (H, W) with values in [0, 1]
            # Convert to uint8 and scale to [0, 255] to show full gradient
            affordance_map_uint8 = (affordance_map * 255).astype(np.uint8)
            # Apply HOT colormap for heatmap visualization (black for low values, red/yellow/white for high)
            # HOT: pure black (low) -> red -> yellow -> white (high)
            affordance_colored = cv2.applyColorMap(affordance_map_uint8, cv2.COLORMAP_HOT)
            affordance_path = os.path.join(self.frames_dir, f"{frame_prefix}_affordance_primitive_{i}.png")
            cv2.imwrite(affordance_path, affordance_colored)
        
        # Also save max over primitives for reference with colormap
        if num_primitives > 1:
            max_affordance_map = np.max(affordance_maps, axis=0)  # (H, W)
            max_affordance_map_uint8 = (max_affordance_map * 255).astype(np.uint8)
            # Apply HOT colormap for heatmap visualization (black for low values, red/yellow/white for high)
            max_affordance_colored = cv2.applyColorMap(max_affordance_map_uint8, cv2.COLORMAP_HOT)
            max_path = os.path.join(self.frames_dir, f"{frame_prefix}_affordance_max.png")
            cv2.imwrite(max_path, max_affordance_colored)
        
        save_time = time.monotonic() - save_start
        self._log(f"Saved frame {self.frame_counter-1} to {self.frames_dir}: camera0_main_rgb and {num_primitives} affordance maps (save time: {save_time:.3f} s)")
        
        return affordance_result

    def handle_request(self, obs_dict_np: dict):
        print(f"[JACK DEBUG] Received request #{self.frame_counter + 1}")
        start_time = time.monotonic()
        affordance_result = self.predict_affordance(obs_dict_np)
        self._log(f'Inference time: {time.monotonic() - start_time:.3f} s')
        
        # Return a dummy action array so eval_arx5.py doesn't crash
        # eval_arx5.py expects action.shape[-1] == 10 * len(robots_config)
        # Infer number of robots from observation keys
        num_robots = 1
        for key in obs_dict_np.keys():
            if key.startswith('robot') and '_eef_pos' in key:
                try:
                    # Extract robot ID from key like "robot0_eef_pos" or "robot1_eef_pos"
                    robot_id_str = key.split('robot')[1].split('_')[0]
                    robot_id = int(robot_id_str)
                    num_robots = max(num_robots, robot_id + 1)
                except (ValueError, IndexError):
                    pass
        
        # Return dummy action: (action_horizon=1, action_dim=10*num_robots)
        # This is just for testing affordance, so the action won't be executed
        dummy_action = np.zeros((1, 10 * num_robots), dtype=np.float32)
        
        # Return a dict with both action (for eval_arx5.py) and affordance_result (for GUI)
        # eval_arx5.py will need to handle dict returns, but for now we'll return just action for compatibility
        # Store affordance result for potential GUI access via a separate method
        self._last_affordance_result = affordance_result
        
        return dummy_action


class AffordancePolicyInferenceNode(BaseInferenceNode):
    """
    Inference node that combines affordance with policy, with no port
    forwarding. 
    """ 
    def __init__(self, policy_checkpoint_path: str, affordance_checkpoint_path: str,
        ip: str, port: int, device: str, affordance_num_primitives: int, affordance_input_type: str,
        goal_video_path: str, affordance_model_type: str = 'dinov3', wandb_project: str = None, wandb_entity: str = None
    ):
        # Set service_name early for logging
        self.service_name = 'affordance_policy'

        self.policy_ckpt_path = policy_checkpoint_path
        self.affordance_ckpt_path = affordance_checkpoint_path
        self.device = device
        self.num_primitives = affordance_num_primitives
        self.affordance_input_type = affordance_input_type
        self.affordance_model_type = affordance_model_type
        self.wandb_project = wandb_project
        self.wandb_entity = wandb_entity
        self.goal_video_path = goal_video_path
        self._goal_frame = self._load_goal_frame()
        self.create_affordance_model()
        self.create_policy_model()
        super().__init__(self.service_name, ip, port)
        if self._goal_frame is None:
            raise RuntimeError(f"Failed to load last frame from goal video: {self.goal_video_path}")
        self._log(f"Loaded goal frame from last frame of {self.goal_video_path}")
         

    def create_affordance_model(self):
        """
        wrapper around _create_affordance_model()
        """
        print(f"[JACK DEBUG: file: detached_inference.py, class: AffordancePolicyInferenceNode, function: create_affordance_model()]")
        print(f"loading affordance checkpoint from {self.affordance_ckpt_path}")

        self.affordance_checkpoint = load_checkpoint_with_wandb_fallback(
            self.affordance_ckpt_path,
            self.device,
            wandb_project=self.wandb_project,
            wandb_entity=self.wandb_entity
        )

        # Extract model state dict
        affordance_model_state_dict = extract_model_state_dict(self.affordance_checkpoint)

        # Debug: print first few keys from state dict
        state_dict_keys = list(affordance_model_state_dict.keys())
        print(f"[affordance] DEBUG: State dict has {len(state_dict_keys)} keys")
        print(f"[affordance] DEBUG: First 10 keys: {state_dict_keys[:10]}")
        print(f"[affordance] DEBUG: Last 10 keys: {state_dict_keys[-10:]}")

        # Check for module. prefix (DDP wrapper)
        has_module_prefix = any(k.startswith('module.') for k in state_dict_keys)
        print(f"[affordance] DEBUG: Has 'module.' prefix: {has_module_prefix}")

        # If state dict has module. prefix, remove it
        if has_module_prefix:
            print(f"[affordance] Removing 'module.' prefix from state dict keys")
            affordance_model_state_dict = {k.replace('module.', ''): v for k, v in affordance_model_state_dict.items()}

        affordance_checkpoint_cfg = None
        # Get configuration from the checkpoint
        # Note: checkpoint saves config under 'config' key (see affordance_utils.py create_model_checkpoint)
        if isinstance(self.affordance_checkpoint, dict):
            # Try 'config' first (new format), then 'cfg' (old format) for backwards compatibility
            affordance_checkpoint_cfg = self.affordance_checkpoint.get('config',
                                                                       self.affordance_checkpoint.get('cfg', {}))
            if affordance_checkpoint_cfg:
                self.affordance_input_type = affordance_checkpoint_cfg.get('input_type', self.affordance_input_type)
                self.num_primitives = affordance_checkpoint_cfg.get('num_primitives', self.num_primitives)
                print(f"[create_affordance_model] Loaded config from checkpoint: {self.affordance_ckpt_path}")
                print(f"[create_affordance_model] Input type: {self.affordance_input_type}")
                print(f"[create_affordance_model] Num primitives: {self.num_primitives}")
            else:
                print(f"[create_affordance_model] WARNING: No config found in checkpoint, using defaults")

        # Get input channels
        self.affordance_in_channels = get_input_channels(self.affordance_input_type)
        print(f"[create_affordance_model] Affordance input channels: {self.affordance_in_channels}")

        # Initialize model
        self.affordance_model = self._create_affordance_model(affordance_checkpoint_cfg, state_dict_keys)
        self.affordance_model.load_state_dict(affordance_model_state_dict)
        self.affordance_model.to(self.device)
        self.affordance_model.eval()

        # Get affordance model's expected input size (for resolution handling)
        self.affordance_expected_input_size = None
        if hasattr(self.affordance_model, 'input_size'):
            self.affordance_expected_input_size = self.affordance_model.input_size
            print(f"[affordance] affordance model expects input size: {self.affordance_expected_input_size}")
        else:
            self.affordance_expected_input_size = (224, 224)
            print(f"[affordance] affordance model input size is not specified, defaulting to {self.affordance_expected_input_size}")  
        print(f"[affordance] affordance model loaded succesfully")

    def _create_affordance_model(self, affordance_checkpoint_cfg, state_dict_keys):
        """
        Create affordance model based on the configuration.
        Extracts all parameters from checkpoint config to ensure consistency with training.

        Args:
            affordance_checkpoint_cfg: Configuration from checkpoint
            state_dict_keys: List of keys from the checkpoint's state dict (used to detect architecture)
        """
        if self.affordance_model_type == 'simple':
            affordance_model = SimpleMultiPrimitiveUnet(
                in_channels=self.affordance_in_channels,
                out_channels = self.num_primitives
            )
        elif self.affordance_model_type == 'dinov3':
            # Extract model config with defaults matching training script
            # (from train_multi_primitive_affordance.py at commit 32ff61ec)
            model_cfg = affordance_checkpoint_cfg.get('model', {}) if affordance_checkpoint_cfg else {}

            # Debug: print the full checkpoint config structure
            if affordance_checkpoint_cfg:
                print(f"[affordance] DEBUG: checkpoint_cfg keys: {list(affordance_checkpoint_cfg.keys())}")
                print(f"[affordance] DEBUG: Full model_cfg: {model_cfg}")

            # Input size
            affordance_input_size = tuple(model_cfg.get('input_size', [224, 224]))
            print(f"[affordance] Input size: {affordance_input_size}")

            # DINOv3 model name
            dinov3_model = model_cfg.get('dinov3_model', 'facebook/dinov3-vitb16-pretrain-lvd1689m')
            print(f"[affordance] DINOv3 model: {dinov3_model}")

            # Transformer architecture parameters
            d_model = model_cfg.get('d_model', 768)
            num_heads = model_cfg.get('num_heads', 12)
            num_decoder_layers = model_cfg.get('num_decoder_layers', 6)
            dim_feedforward = model_cfg.get('dim_feedforward', 3072)
            dropout_rate = model_cfg.get('dropout_rate', 0.1)

            # Architecture flags - CRITICAL: must match training config exactly
            freeze_dinov3 = model_cfg.get('freeze_dinov3', True)
            use_positional_encoding = model_cfg.get('use_positional_encoding', True)
            use_cross_attention = model_cfg.get('use_cross_attention', True)

            # Debug: check what's in model_cfg
            print(f"[affordance] DEBUG: model_cfg keys: {list(model_cfg.keys())}")
            print(f"[affordance] DEBUG: 'multi_scale_output' in model_cfg: {'multi_scale_output' in model_cfg}")
            if 'multi_scale_output' in model_cfg:
                print(f"[affordance] DEBUG: model_cfg['multi_scale_output'] = {model_cfg['multi_scale_output']}")

            # CRITICAL FIX: The checkpoint config may say multi_scale_output=True, but older checkpoints
            # were trained with a different model architecture that used progressive_upsampling.
            # We need to detect the actual architecture from the state dict keys.
            has_progressive_upsampling = any('progressive_upsampling' in k for k in state_dict_keys)
            has_multi_scale_upsampling = any('multi_scale_upsampling' in k for k in state_dict_keys)

            print(f"[affordance] DEBUG: Checkpoint has 'progressive_upsampling': {has_progressive_upsampling}")
            print(f"[affordance] DEBUG: Checkpoint has 'multi_scale_upsampling': {has_multi_scale_upsampling}")

            # If checkpoint has progressive_upsampling, use multi_scale_output=False regardless of config
            if has_progressive_upsampling and not has_multi_scale_upsampling:
                print(f"[affordance] OVERRIDE: Checkpoint uses old 'progressive_upsampling' architecture")
                print(f"[affordance] OVERRIDE: Setting multi_scale_output=False to match checkpoint")
                multi_scale_output = False
            else:
                multi_scale_output = model_cfg.get('multi_scale_output', True)

            # Detect feature_fusion_strategy from state dict
            # - 'concat': single Conv2d -> has 'feature_fusion.weight' and 'feature_fusion.bias'
            # - 'attention': Sequential with Conv2d, BatchNorm2d, GELU, SpatialAttention -> has 'feature_fusion.0.weight', etc.
            # - 'add': Identity (no parameters)
            has_simple_fusion = 'feature_fusion.weight' in state_dict_keys and 'feature_fusion.0.weight' not in state_dict_keys
            has_complex_fusion = 'feature_fusion.0.weight' in state_dict_keys

            if has_simple_fusion:
                print(f"[affordance] OVERRIDE: Checkpoint uses simple feature_fusion (Conv2d)")
                print(f"[affordance] OVERRIDE: Setting feature_fusion_strategy='concat' to match checkpoint")
                feature_fusion_strategy = 'concat'
            elif has_complex_fusion:
                feature_fusion_strategy = model_cfg.get('feature_fusion_strategy', 'attention')
            else:
                # No fusion parameters, likely 'add' strategy
                feature_fusion_strategy = model_cfg.get('feature_fusion_strategy', 'attention')

            print(f"[affordance] Model architecture:")
            print(f"  d_model={d_model}, num_heads={num_heads}, num_decoder_layers={num_decoder_layers}")
            print(f"  dim_feedforward={dim_feedforward}, dropout={dropout_rate}")
            print(f"  freeze_dinov3={freeze_dinov3}, use_positional_encoding={use_positional_encoding}")
            print(f"  use_cross_attention={use_cross_attention}, multi_scale_output={multi_scale_output}")
            print(f"  feature_fusion_strategy={feature_fusion_strategy}")

            # Get HuggingFace token for authentication
            hf_token = self._get_huggingface_token()
            if hf_token:
                print(f"[affordance] Using HuggingFace token for authentication")

            affordance_model = DinoV3DensePredictorTransformer(
                in_channels=self.affordance_in_channels,
                out_channels=self.num_primitives,
                dinov3_model=dinov3_model,
                input_size=affordance_input_size,
                d_model=d_model,
                num_heads=num_heads,
                num_decoder_layers=num_decoder_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout_rate,
                freeze_dinov3=freeze_dinov3,
                use_positional_encoding=use_positional_encoding,
                use_cross_attention=use_cross_attention,
                multi_scale_output=multi_scale_output,
                feature_fusion_strategy=feature_fusion_strategy,
                hf_token=hf_token,
            )
        else:
            affordance_model = MultiPrimitiveUnet(
                in_channels=self.affordance_in_channels,
                out_channels=self.num_primitives
            )
        return affordance_model
    


    def create_policy_model(self):
        '''
            Loads the diffusion policy model from training checkpoint. This is modeled after policyinferencenode
        '''
        print(f"[affordance_policy] Loading policy checkpoint from {self.policy_ckpt_path}")
        ckpt_path = self.policy_ckpt_path
        if not ckpt_path.endswith('.ckpt'):
            ckpt_path = os.path.join(ckpt_path, 'checkpoints', 'latest.ckpt')
        self.policy_ckpt_path = ckpt_path

        payload = torch.load(open(self.policy_ckpt_path, 'rb'),
            map_location='cpu', # is this okay? Ultimately we want it to be on the GPU. does this make a difference?
            pickle_module=dill)
        self.policy_cfg = payload['cfg']

        # for debugging purposes I'm going to export cfg to yaml
        cfg_path = self.policy_ckpt_path.replace('.ckpt', '.yaml')
        with open(cfg_path, 'w') as f:
            f.write(omegaconf.OmegaConf.to_yaml(self.policy_cfg))
            print(f"[affordance_policy] Exported policy config to {cfg_path}")
        
        print(
            f"[affordance_policy] Loading configure: {self.policy_cfg.name}, "
            f"workspace: {self.policy_cfg._target_}, "
            f"policy: {self.policy_cfg.model._target_}, "
            f"model_name: {self.policy_cfg.model.obs_encoder.model_name}"
        )

        self.obs_res = get_real_obs_resolution(self.policy_cfg.task.shape_meta)
        self.get_class_start_time = time.monotonic()

        # Instantiate workspace and load payload
        cls = hydra.utils.get_class(self.policy_cfg._target_)
        self.workspace = cls(self.policy_cfg)
        self.workspace: BaseWorkspace
        self.workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        # Get policy model
        self.policy: BaseImagePolicy = self.workspace.model
        if self.policy_cfg.training.use_ema:
            self.policy = self.workspace.ema_model
            print("[affordance_policy] Using EMA model")

        # fixing number of diffusion steps for inference
        self.policy.num_inference_steps = 16

        obs_pose_rep = self.policy_cfg.task.pose_repr.obs_pose_repr
        action_pose_repr = self.policy_cfg.task.pose_repr.action_pose_repr
        print('[affordance_policy] obs_pose_rep', obs_pose_rep)
        print('[affordance_policy] action_pose_repr', action_pose_repr)

        self.policy.eval().to(self.device)

        if hasattr(self.policy, "reset"):
            self.policy.reset()

        # load affordance normalization stats (from zarr)
        self.affordance_maps_zarr_path = None
        if hasattr(self.policy_cfg.task, "affordance_path"):
            self.affordance_maps_zarr_path = self.policy_cfg.task.affordance_path
            self._log(
                "[affordance_policy] Using affordance maps path from policy "
                f"config: {self.affordance_maps_zarr_path}"
            )

        self._load_affordance_normalization_stats(self.affordance_maps_zarr_path)

    def predict_action(self, obs_dict_np: dict):
        '''
        In this function we want to
        1. Run affordance model on camera0_main_rgb
        2. Insert affordance maps into obs_dict_np['camera0_main_affordance'].
        3. Run diffusion policy using both RGB + affordance
        '''

        # Step 1: affordance prediction: logits [T, num_primitives, H, W] on self.device
        logits = self.predict_affordance(obs_dict_np)

        # Convert logits to [0, 1] maps via sigmoid to match the range of stored maps. IMPORTANT: Jack verify this is correct
        with torch.no_grad():
            affordance_maps = self._normalize_affordance_logits(logits) # normalization by stats happens here

        # Step 2: Insert into obs dict as a torch tensor
        obs_with_aff = dict(obs_dict_np) # shallow copy
        obs_with_aff['camera0_main_affordance'] = affordance_maps

        # Step 3: Convert everything to torch and call policy.predict_action
        with torch.no_grad():
            obs_torch = self._to_torch_batch(obs_with_aff)
            # obs_torch[key] has shape [B=1, T, C, H, W], consistent with training.
            result = self.policy.predict_action(obs_torch)
            # result['action_pred']: [B, action_horizon, action_dim]
            action = result['action_pred'][0].detach().cpu().numpy()
        return action

    def handle_request(self, obs_dict_np: dict):
        print(f"[JACK DEBUG affordancepolicyinferencenode]: received request")
        start_time = time.monotonic()
        action = self.predict_action(obs_dict_np)
        self._log(f'Inference time: {time.monotonic() - start_time:.3f} s')
        return action



    # JACK: NOW SUPPORTS BATCH OF CURRENT RGB IMAGES
    def preprocess_affordance_input(self, current_rgb: np.ndarray, goal_rgb: np.ndarray) -> torch.Tensor:
        """
        Preprocess input images for the affordance model.

        current_rgb:
            - either (H, W, 3)  for a single frame
            - or     (T, H, W, 3) for a batch of T frames

        goal_rgb:
            - (H_g, W_g, 3)      (will be broadcast over T frames)

        Returns:
            inputs: torch.Tensor of shape [T, in_channels, H, W]
        """
        current_rgb = np.array(current_rgb)
        goal_rgb = np.array(goal_rgb)

        # ----- Handle current_rgb as single frame or batch -----
        if current_rgb.ndim == 3:
            # (H, W, 3) -> (1, H, W, 3)
            current_rgb = current_rgb[None, ...]
        elif current_rgb.ndim != 4:
            raise ValueError(
                f"current_rgb must have shape (H,W,3) or (T,H,W,3), got {current_rgb.shape}"
            )

        T, cur_h, cur_w, cur_c = current_rgb.shape
        if cur_c != 3:
            raise ValueError(f"Expected current_rgb with 3 channels, got {cur_c}")

        # ----- Broadcast goal_rgb to T frames -----
        if goal_rgb.ndim == 3:
            # (H_g, W_g, 3) -> (T, H_g, W_g, 3)
            goal_rgb = np.broadcast_to(goal_rgb[None, ...], (T,) + goal_rgb.shape)
        elif goal_rgb.ndim == 4:
            # Allow (1, H_g, W_g, 3) -> (T, H_g, W_g, 3)
            if goal_rgb.shape[0] == 1 and T > 1:
                goal_rgb = np.broadcast_to(goal_rgb, (T,) + goal_rgb.shape[1:])
            elif goal_rgb.shape[0] != T:
                raise ValueError(
                    f"goal_rgb batch size {goal_rgb.shape[0]} does not match current_rgb batch size {T}"
                )
        else:
            raise ValueError(
                f"goal_rgb must have shape (H,W,3) or (T,H,W,3), got {goal_rgb.shape}"
            )

        # Validate channels
        if goal_rgb.shape[-1] != 3:
            raise ValueError(f"Expected goal_rgb with 3 channels, got {goal_rgb.shape[-1]}")

        # ----- Resize each (current, goal) pair to model input size -----
        target_h, target_w = self.affordance_expected_input_size
        processed_pairs = []

        for t in range(T):
            cur = current_rgb[t]
            gol = goal_rgb[t]

            # Resize if needed
            if cur.shape[0:2] != (target_h, target_w):
                cur = cv2.resize(cur, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            if gol.shape[0:2] != (target_h, target_w):
                gol = cv2.resize(gol, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

            # (H, W, 3) -> (3, H, W)
            cur_chw = cur.astype(np.float32).transpose(2, 0, 1)
            gol_chw = gol.astype(np.float32).transpose(2, 0, 1)

            # Concatenate channels: [6, H, W]
            concatenated = np.concatenate([cur_chw, gol_chw], axis=0)
            processed_pairs.append(concatenated)

        # Stack into batch: [T, 6, H, W]
        inputs = np.stack(processed_pairs, axis=0)

        # To tensor and normalize
        inputs = torch.from_numpy(inputs)  # [T, in_channels, H, W]
        inputs = normalize_inputs(inputs, self.affordance_input_type)

        return inputs.to(self.device)


    def predict_affordance(self, obs_dict_np: dict) -> torch.Tensor:
        """
        Predict affordance maps from the current RGB observation and goal frame.

        Args:
            obs_dict_np: dict containing 'camera0_main_rgb' with shape (T, C, H, W)

        Returns:
            affordance_maps: tensor of shape [T, num_primitives, H, W]
                            (one affordance per input frame)
        """
        if 'camera0_main_rgb' not in obs_dict_np:
            raise ValueError("obs_dict_np must contain 'camera0_main_rgb'")

        # camera_rgb: (T, C, H, W)
        camera_rgb = obs_dict_np['camera0_main_rgb']       # usually a np.ndarray already
        camera_rgb = np.array(camera_rgb)                  # ensure numpy

        if camera_rgb.ndim != 4 or camera_rgb.shape[1] != 3:
            raise ValueError(
                f"Expected camera0_main_rgb with shape (T, 3, H, W), got {camera_rgb.shape}"
            )

        # (T, C, H, W) -> (T, H, W, C)
        current_rgb = np.transpose(camera_rgb, (0, 2, 3, 1))  # (T, H, W, 3)

        # Ensure uint8 0–255 for current frames
        if current_rgb.dtype != np.uint8:
            if current_rgb.max() <= 1.0:
                current_rgb = (current_rgb * 255).astype(np.uint8)
            else:
                current_rgb = current_rgb.astype(np.uint8)

        # Goal frame: (H, W, 3), uint8 already from _load_goal_frame
        goal_rgb = self._goal_frame.copy()

        # Preprocess to tensor [T, in_channels, H, W]
        inputs = self.preprocess_affordance_input(current_rgb, goal_rgb)

        with torch.no_grad():
            logits = self.affordance_model(inputs)  # [T, num_primitives, H, W]

        # [JACK] no augmentations here
        return logits  # shape [T, num_primitives, H, W]




    def _load_goal_frame(self):
        if not os.path.exists(self.goal_video_path):
            raise FileNotFoundError(f"Goal video not found: {self.goal_video_path}")
        cap = cv2.VideoCapture(self.goal_video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open goal video: {self.goal_video_path}")
        last_frame: np.ndarray = None
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                last_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
        return last_frame

    def _to_torch_batch(self, obs_dict_np_or_torch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Convert a mixed numpy/torch dict to a dict of torch tensors with batch dimensions
        """
        obs_torch: Dict[str, torch.Tensor] = {}
        for key, value in obs_dict_np_or_torch.items():
            if isinstance(value, np.ndarray):
                tensor = torch.from_numpy(value).unsqueeze(0).to(self.device)
            elif isinstance(value, torch.Tensor):
                tensor = value
                # if it's [T, C, H, W], add batch dim
                if tensor.dim() == 4:
                    tensor = tensor.unsqueeze(0)
                tensor = tensor.to(self.device)
            else:
                raise TypeError(f"Unsupported type for key '{key}': {type(value)}")
            obs_torch[key] = tensor
        return obs_torch

    def _load_affordance_normalization_stats(self, affordance_maps_path: Optional[str]):
        """
        Load global_mean and global_std from the affordance_maps zarr file created
        by extract_affordance_maps.py.
        """
        self.affordance_global_mean = None
        self.affordance_global_std = None

        if not affordance_maps_path:
            self._log("[affordance_policy] No affordance_path in policy config; "
            "will use sigmoid() fallback for affordance normalization") # probably want to just error out instead of falling back to sigmoid, should check
            return
        
        if not os.path.exists(affordance_maps_path):
            self._log(f"[affordance_policy] Affordance maps path not found: "
            f"{affordance_maps_path}; using sigmoid() fallback.")
            return
        
        try:
            with zarr.ZipStore(affordance_maps_path, mode='r') as store:
                root = zarr.group(store)
                self.affordance_global_mean = float(root['global_mean'][0])
                self.affordance_global_std = float(root['global_std'][0])

                self._log(
                    "[affordance_policy] Loaded affordance stats from "
                    f"{affordance_maps_path}: "
                    f"mean={self.affordance_global_mean:.4f}, "
                    f"std={self.affordance_global_std:.4f}"
                )
        except Exception as e:
            self._log(
                "[affordance_policy] Failed to load affordance stats from "
                f"{affordance_maps_path}: {e}; using sigmoid() fallback"
            )

            self.affordance_global_mean = None
            self.affordance_global_std = None
    
    def _normalize_affordance_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Match extract_affordance_maps normalization:
        x = (logits - mean) / std
        x = clip(x, -4, 4)
        x = (x + 4) / 8 -> [0, 1]

        If we don't have stats, fall back to sigmoid()
        """
        mean = getattr(self, "affordance_global_mean", None)
        std = getattr(self, "affordance_global_std", None)

        if mean is None or std is None or std < 1e-8:
            # Fallback: sigmoid
            self._log("[affordance_policy] Using sgimoid() fallback for "
                "affordance normalization")
            return torch.sigmoid(logits)

        mean_t = torch.as_tensor(mean, device=logits.device, dtype=logits.dtype)
        std_t = torch.as_tensor(std, device=logits.device, dtype=logits.dtype)

        x = (logits - mean_t) / (std_t + 1e-8)
        x = torch.clamp(x, -4.0, 4.0)
        x = (x + 4.0) / 8.0 # now in [0, 1]
        return x

    @staticmethod
    def _get_huggingface_token() -> Optional[str]:
        """Get HuggingFace token from environment or cache."""
        import os
        hf_token = os.environ.get('HF_TOKEN')
        if not hf_token:
            # Try to read from cache
            token_path = os.path.expanduser('~/.cache/huggingface/token')
            if os.path.exists(token_path):
                with open(token_path, 'r') as f:
                    hf_token = f.read().strip()
        return hf_token

def run_policy_inference_node(policy_checkpoint, ip, port, device):
    node = PolicyInferenceNode(policy_checkpoint, ip, port, device)
    node.run_node()

def run_progression_inference_node(progression_input, ip, port, device):
    node = ProgressionInferenceNode(progression_input, ip, port, device)
    node.run_node()

def run_affordance_inference_node(
    affordance_checkpoint,
    goal_video_path,
    ip,
    port,
    device,
    affordance_input_type,
    affordance_num_primitives,
    affordance_model_type,
    affordance_dinov3_model,
    wandb_project,
    wandb_entity,
):
    node = AffordanceInferenceNode(
        affordance_checkpoint_path=affordance_checkpoint,
        goal_video_path=goal_video_path,
        ip=ip,
        port=port,
        device=device,
        affordance_input_type=affordance_input_type,
        affordance_num_primitives=affordance_num_primitives,
        affordance_model_type=affordance_model_type,
        affordance_dinov3_model=affordance_dinov3_model,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
    )
    node.run_node()
    
def run_affordance_policy_inference_node(
    policy_checkpoint,
    affordance_checkpoint,
    ip,
    port,
    device,
    affordance_input_type,
    affordance_num_primitives,
    affordance_model_type,
    wandb_project,
    wandb_entity,
    policy_forward_ip,
    policy_forward_port,
    policy_request_timeout_ms,
    enable_gui,
    goal_video_path
):
    node = AffordancePolicyInferenceNode(
        policy_checkpoint_path=policy_checkpoint,
        affordance_checkpoint_path=affordance_checkpoint,
        ip=ip,
        port=port,
        device=device,
        affordance_num_primitives=affordance_num_primitives,
        affordance_input_type=affordance_input_type,
        affordance_model_type=affordance_model_type,
        goal_video_path=goal_video_path,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
    )
    node.run_node()


@click.command()
@click.option('--policy_checkpoint', '-i', required=False, help='Path to policy checkpoint')
@click.option('--progression_input', '-g', required=False, help='Path to progression checkpoint')
@click.option('--ip', default="0.0.0.0")
@click.option('--policy_port', default=8766, help="Port to listen on for policy inference")
@click.option('--progression_port', default=8764, help="Port to listen on for progression inference")
@click.option('--device', default="cuda", help="Device to run on")
@click.option('--affordance_checkpoint', required=False, help='Path to affordance checkpoint or wandb artifact')
@click.option('--affordance_policy_port', default=8768, help="Port to listen on for affordance policy inference")
@click.option('--affordance_input_type', default='rgb', help="Input type for affordance model: rgb, depth, or rgb_depth")
@click.option('--affordance_num_primitives', default=2, type=int, help="Number of primitive channels for affordance model")
@click.option('--affordance_model_type', default='simple', help="Affordance model architecture: simple, original, or dinov3")
@click.option('--affordance_dinov3_model', default=None, help="DINOv3 model identifier (e.g., 'facebook/dinov2-base') or local path. Overrides checkpoint config.")
@click.option('--affordance_wandb_project', default=None, help="Wandb project for affordance artifacts")
@click.option('--affordance_wandb_entity', default=None, help="Wandb entity for affordance artifacts")
@click.option('--affordance_forward_ip', default='127.0.0.1', help="Policy service IP that affordance node forwards to")
@click.option('--affordance_forward_port', default=None, type=int, help="Policy service port (defaults to --policy_port)")
@click.option('--affordance_policy_timeout_ms', default=None, type=int, help="Timeout (ms) for forwarding to policy service")
@click.option('--affordance_gui/--no_affordance_gui', default=False, help="Show affordance overlay GUI windows")
@click.option('--goal_video_path', default=None, help="Optional demonstration video providing goal frames (RGB)")
@click.option('--affordance_test_mode', is_flag=True, default=False, help="Run standalone affordance test node (requires --affordance_checkpoint and --goal_video_path)")
@click.option('--affordance_test_port', default=8767, type=int, help="Port for affordance test node (default: 8767)")
def main(
    policy_checkpoint,
    progression_input,
    ip,
    policy_port,
    progression_port,
    device,
    affordance_checkpoint,
    affordance_policy_port,
    affordance_input_type,
    affordance_num_primitives,
    affordance_model_type,
    affordance_dinov3_model,
    affordance_wandb_project,
    affordance_wandb_entity,
    affordance_forward_ip,
    affordance_forward_port,
    affordance_policy_timeout_ms,
    affordance_gui,
    goal_video_path,
    affordance_test_mode,
    affordance_test_port,
):
    services = []

    # Handle affordance test mode (standalone affordance node)
    if affordance_test_mode:
        if affordance_checkpoint is None:
            raise click.UsageError("Affordance test mode requires --affordance_checkpoint.")
        if goal_video_path is None:
            raise click.UsageError("Affordance test mode requires --goal_video_path.")
        
        services.append((
            'affordance-test',
            run_affordance_inference_node,
            (
                affordance_checkpoint,
                goal_video_path,
                ip,
                affordance_test_port,
                device,
                affordance_input_type,
                affordance_num_primitives,
                affordance_model_type,
                affordance_dinov3_model,
                affordance_wandb_project,
                affordance_wandb_entity,
            ),
        ))
        
        # Run the affordance test node and exit
        if not services:
            raise click.UsageError("No services to run.")
        
        # Run one service per process; fork for all but one.
        for name, target, args in services[:-1]:
            pid = os.fork()
            if pid == 0:
                try:
                    target(*args)
                finally:
                    os._exit(0)
        
        # Run final service in current process (blocks).
        _, final_target, final_args = services[-1]
        final_target(*final_args)
        return

    if policy_checkpoint is not None and affordance_checkpoint is None:
        services.append((
            'policy',
            run_policy_inference_node,
            (policy_checkpoint, ip, policy_port, device),
        ))

    if progression_input is not None:
        services.append((
            'progression',
            run_progression_inference_node,
            (progression_input, ip, progression_port, device),
        ))

    if affordance_checkpoint is not None:
        if policy_checkpoint is None:
            raise click.UsageError("Affordance service requires --policy_checkpoint.")
        if goal_video_path is None:
            raise click.UsageError("Affordance service requires --goal_video_path to be specified.")

        forward_port = affordance_forward_port or policy_port
        forward_ip = affordance_forward_ip

        services.append((
            'affordance',
            run_affordance_policy_inference_node,
            (
                policy_checkpoint,
                affordance_checkpoint,
                ip,
                affordance_policy_port,
                device,
                affordance_input_type,
                affordance_num_primitives,
                affordance_model_type,
                affordance_wandb_project,
                affordance_wandb_entity,
                forward_ip,
                forward_port,
                affordance_policy_timeout_ms,
                affordance_gui,
                goal_video_path,
            ),
        ))

    if not services:
        raise click.UsageError("At least one of --policy_checkpoint, --progression_input, or --affordance_checkpoint must be provided.")

    # Run one service per process; fork for all but one.
    # Launch all but the last service in child processes.
    for name, target, args in services[:-1]:
        pid = os.fork()
        if pid == 0:
            try:
                target(*args)
            finally:
                os._exit(0)

    # Run final service in current process (blocks).
    _, final_target, final_args = services[-1]
    final_target(*final_args)
                

if __name__ == '__main__':
    main()