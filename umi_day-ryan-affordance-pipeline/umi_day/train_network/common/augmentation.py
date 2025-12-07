import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
from typing import Sequence, List, Dict
from omegaconf import DictConfig, ListConfig
import torch

_SPATIAL_TYPES = {"RandomCrop", "CenterCrop"}  # add more names if needed
_COLOR_TYPES = (T.ColorJitter, )  # colour-space classes

class ImageAugmentation:
   """
   Apply spatial transforms to all image-like observation fields (RGB, affordance, depth) and color transforms to RGB fields only.
   Expected shapes:
    - RGB: (B, 3, H, W)
    - Affordance: (B, 1, H, W)
    - Depth: (B, 1, H, W)
    observation fields in keys must shared H and W dimensions.
   """
   def __init__(self, shape_meta, transforms: DictConfig, keys: Sequence[str]) -> None: 
      # Filter keys to only include those that exist in shape_meta
      self.keys: List[str] = [k for k in keys if k in shape_meta['obs']]
      
      if not self.keys:
         raise ValueError(f"No valid keys found in shape_meta. Provided keys: {keys}, available keys: {list(shape_meta['obs'].keys())}")

      # Keep track of channel count of each observation field for later tensor splitting
      self.key_num_channels: Dict[str, int] = {
         k: shape_meta['obs'][k]['shape'][0] for k in self.keys
      }

      self.spatial_ops = []
      for transform in transforms:
         if isinstance(transform, DictConfig):
            transform_type = transform.get('type', None)
            print(f"Processing transform: {transform_type}")
            ratio = transform.get('ratio', None) 
            print(f"ratio: {ratio}")
            if type(transform) == DictConfig and transform_type in _SPATIAL_TYPES:
               orig_h = shape_meta['obs'][self.keys[0]]['shape'][-2]  # height
               if transform_type == 'RandomCrop':
                  self.spatial_ops.append(
                     lambda x, r=ratio : T.functional.crop(x, *T.RandomCrop.get_params(x, output_size= [int(x.shape[-1] * r), int(x.shape[-2] * r)]))
                  )
               elif transform_type == 'CenterCrop':
                  self.spatial_ops.append(
                     lambda x, r=ratio : T.functional.center_crop(x, output_size=[int(x.shape[-1] * r), int(x.shape[-2] * r)])
                  )
               self.spatial_ops.append(
                  lambda x: T.functional.resize(x, size=orig_h, interpolation=InterpolationMode.NEAREST)
               )
            else: 
               raise ValueError(f"Unsupported transform type: {transform_type}")
         else:
            self.spatial_ops.append(transform)

   def _apply_spatial(self, tensor: torch.Tensor) -> torch.Tensor:
      out = tensor
      for op in self.spatial_ops:
         out = op(out)
      return out

   def apply(self, obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
      # Support batched and time-sequence tensors: [B, T, C, H, W] or [B, T, 1, H, W]
      B = obs[self.keys[0]].shape[0]  # batch size
      T = obs[self.keys[0]].shape[1]  # time/horizon
      H, W = obs[self.keys[0]].shape[-2:]
      for key in self.keys:
         assert obs[key].shape[-2:] == (H, W), f"Shape mismatch for key {key}: expected ({H}, {W}), got {obs[key].shape[-2:]}"
      out = {k: obs[k].clone() for k in self.keys}
      for b in range(B):
         for t in range(T):
            # concatenate tensors along channel dimension
            slices = []
            for key in self.keys:
               tensor = obs[key][b, t]  # (C, H, W) or (1, H, W)
               if tensor.ndim == 2:
                  tensor = tensor.unsqueeze(0)
               slices.append(tensor)
            concat = torch.cat(slices, dim=0)  # (C1 + C2 + ..., H, W)
            # apply spatial transforms
            transformed = self._apply_spatial(concat)
            # split back into original channels
            c_start = 0
            for key in self.keys:
               c_len = self.key_num_channels[key]
               out[key][b, t] = transformed[c_start:c_start + c_len]
               c_start += c_len
      return out