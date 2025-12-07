"""Modified from original UMI diffusion policy implementation to only apply image augmentations during eval."""

import copy

import timm
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import logging
from omegaconf import DictConfig
import torchvision.utils as vutils

from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin

from diffusion_policy.common.pytorch_util import replace_submodules
from umi_day.train_network.common.augmentation import ImageAugmentation

logger = logging.getLogger(__name__)

class AttentionPool2d(nn.Module):
    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(spacial_dim ** 2 + 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.flatten(start_dim=2).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1], key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )
        return x.squeeze(0)
    

class TimmObsEncoder(ModuleAttrMixin):
    def __init__(
        self,
        shape_meta: dict,
        model_name: str,
        pretrained: bool,
        frozen: bool,
        global_pool: str,
        eval_transforms: list,
        use_group_norm: bool=False,
        share_rgb_model: bool=False,
        imagenet_norm: bool=False,
        feature_aggregation: str='spatial_embedding',
        downsample_ratio: int=32,
        position_encording: str='learnable',
        use_vision_norm: bool=True,
        train_image_augmentation: ImageAugmentation=None
    ):
        """
        Assumes rgb input: B,T,C,H,W
        Assumes low_dim input: B,T,D
        Assumes depth input: B,T,1,H,W
        Assumes affordance input: B,T,C,H,W (C can be 1 or more channels)
        """
        super().__init__()
        rgb_keys = list()
        affordance_keys = list()
        depth_keys = list()
        low_dim_keys = list()
        key_model_map = nn.ModuleDict()
        key_transform_map = nn.ModuleDict()
        key_shape_map = dict()

        is_using_rgb = any(
            v['type'] == 'rgb'
            for _, v in shape_meta['obs'].items()
        )
        is_using_affordance = any(
            v['type'] == 'affordance'
            for _, v in shape_meta['obs'].items()
        )
        is_using_depth = any(
            v['type'] == 'depth'
            for _, v in shape_meta['obs'].items()
        )
        
        assert global_pool == ''
        
        # Check for concatenated input scenarios - only RGB+Affordance and Depth+Affordance
        is_rgb_affordance_concat = is_using_rgb and is_using_affordance and not is_using_depth
        is_depth_affordance_concat = is_using_affordance and is_using_depth

        # Get actual channel counts from shape_meta
        rgb_channels = 3
        depth_channels = 1
        affordance_channels = 1

        # Find affordance channels from shape_meta
        if is_using_affordance:
            for key, attr in shape_meta['obs'].items():
                if attr.get('type') == 'affordance':
                    affordance_channels = attr['shape'][0]  # First dimension is channels
                    break

        # Calculate total channels for concatenated inputs
        if is_rgb_affordance_concat:
            total_channels = rgb_channels + affordance_channels  # RGB + Affordance
        elif is_depth_affordance_concat:
            total_channels = depth_channels + affordance_channels  # Depth + Affordance
        elif is_using_rgb:
            total_channels = rgb_channels
        elif is_using_affordance:
            total_channels = affordance_channels
        elif is_using_depth:
            total_channels = depth_channels
        
        # Create encoder model with appropriate input channels
        encoder_model = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            global_pool=global_pool,
            num_classes=0,
            in_chans=total_channels
        )
        
        if total_channels > 3:
            print(f"Using {model_name} with {total_channels} input channels for concatenated modalities.")

        model_data_config = timm.data.resolve_data_config(encoder_model.pretrained_cfg)
        model_normalization_transform = torchvision.transforms.Normalize(
            mean=model_data_config['mean'],
            std=model_data_config['std']
        )

        if frozen:
            assert pretrained
            if encoder_model is not None:
                for param in encoder_model.parameters():
                    param.requires_grad = False
        
        feature_dim = None
        if model_name.startswith('resnet'):
            if downsample_ratio == 32:
                modules = list(encoder_model.children())[:-2]
                encoder_model = torch.nn.Sequential(*modules)
                feature_dim = 512
            elif downsample_ratio == 16:
                modules = list(encoder_model.children())[:-3]
                encoder_model = torch.nn.Sequential(*modules)
                feature_dim = 256
            else:
                raise NotImplementedError(f"Unsupported downsample_ratio: {downsample_ratio}")
        elif model_name.startswith('convnext'):
            if downsample_ratio == 32:
                modules = list(encoder_model.children())[:-2]
                encoder_model = torch.nn.Sequential(*modules)
                feature_dim = 1024
            else:
                raise NotImplementedError(f"Unsupported downsample_ratio: {downsample_ratio}")

        if use_group_norm and not pretrained:
            encoder_model = replace_submodules(
                root_module=encoder_model,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=(x.num_features // 16) if (x.num_features % 16 == 0) else (x.num_features // 8), 
                    num_channels=x.num_features)
            )
        
        image_shape = None
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            shape = tuple(attr['shape'])
            type = attr.get('type', 'low_dim')
            if type in ['rgb', 'affordance', 'depth']:
                assert image_shape is None or image_shape == shape[1:]
                image_shape = shape[1:]

        if eval_transforms is not None and not isinstance(eval_transforms[0], torch.nn.Module):
            assert eval_transforms[0].type == 'CenterCrop'
            ratio = eval_transforms[0].ratio
            eval_transforms = [
                torchvision.transforms.CenterCrop(size=int(image_shape[0] * ratio)),
                torchvision.transforms.Resize(size=image_shape[0], antialias=True)
            ] + eval_transforms[1:]
        transform = nn.Identity() if eval_transforms is None else torch.nn.Sequential(*eval_transforms)

        for key, attr in obs_shape_meta.items():
            shape = tuple(attr['shape'])
            type = attr.get('type', 'low_dim')
            key_shape_map[key] = shape
            if type == 'rgb':
                rgb_keys.append(key)
                this_transform = transform
                key_transform_map[key] = this_transform
                # Use shared encoder for concatenated inputs or separate for individual
                if is_rgb_affordance_concat:
                    this_model = encoder_model  # Shared encoder for RGB+Affordance
                else:
                    this_model = encoder_model if share_rgb_model else copy.deepcopy(encoder_model)
                key_model_map[key] = this_model
            elif type == 'affordance':
                affordance_keys.append(key)
                this_transform = transform
                key_transform_map[key] = this_transform
                # Use shared encoder for concatenated inputs
                if is_rgb_affordance_concat or is_depth_affordance_concat:
                    this_model = encoder_model  # Shared with concatenated modality
                else:
                    this_model = copy.deepcopy(encoder_model)
                key_model_map[key] = this_model
            elif type == 'depth':
                depth_keys.append(key)
                this_transform = transform
                key_transform_map[key] = this_transform
                # Use shared encoder for concatenated inputs
                if is_depth_affordance_concat:
                    this_model = encoder_model  # Shared encoder for Depth+Affordance
                else:
                    this_model = copy.deepcopy(encoder_model)
                key_model_map[key] = this_model
            elif type == 'low_dim':
                if not attr.get('ignore_by_policy', False):
                    low_dim_keys.append(key)
            else:
                raise RuntimeError(f"Unsupported obs type: {type}")

        feature_map_shape = [x // downsample_ratio for x in image_shape]
            
        rgb_keys = sorted(rgb_keys)
        affordance_keys = sorted(affordance_keys)
        depth_keys = sorted(depth_keys)
        low_dim_keys = sorted(low_dim_keys)

        self.model_name = model_name
        self.shape_meta = shape_meta
        self.key_model_map = key_model_map
        self.key_transform_map = key_transform_map
        self.model_normalization_transform = model_normalization_transform
        self.share_rgb_model = share_rgb_model
        self.rgb_keys = rgb_keys
        self.affordance_keys = affordance_keys
        self.depth_keys = depth_keys
        self.low_dim_keys = low_dim_keys
        self.key_shape_map = key_shape_map
        self.feature_aggregation = feature_aggregation
        self.use_vision_norm = use_vision_norm
        self.train_image_augmentation = train_image_augmentation

        if model_name.startswith('vit'):
            if self.feature_aggregation == 'all_tokens':
                pass
            elif self.feature_aggregation is not None:
                logger.warning(f'vit will use the CLS token. feature_aggregation ({self.feature_aggregation}) is ignored!')
                self.feature_aggregation = None
        
        if self.feature_aggregation == 'soft_attention':
            self.attention = nn.Sequential(
                nn.Linear(feature_dim, 1, bias=False),
                nn.Softmax(dim=1)
            )
        elif self.feature_aggregation == 'spatial_embedding':
            self.spatial_embedding = torch.nn.Parameter(torch.randn(feature_map_shape[0] * feature_map_shape[1], feature_dim))
        elif self.feature_aggregation == 'transformer':
            if position_encording == 'learnable':
                self.position_embedding = torch.nn.Parameter(torch.randn(feature_map_shape[0] * feature_map_shape[1] + 1, feature_dim))
            elif position_encording == 'sinusoidal':
                num_features = feature_map_shape[0] * feature_map_shape[1] + 1
                self.position_embedding = torch.zeros(num_features, feature_dim)
                position = torch.arange(0, num_features, dtype=torch.float).unsqueeze(1)
                div_term = torch.exp(torch.arange(0, feature_dim, 2).float() * (-math.log(2 * num_features) / feature_dim))
                self.position_embedding[:, 0::2] = torch.sin(position * div_term)
                self.position_embedding[:, 1::2] = torch.cos(position * div_term)
            self.aggregation_transformer = nn.TransformerEncoder(
                encoder_layer=nn.TransformerEncoderLayer(d_model=feature_dim, nhead=4),
                num_layers=4)
        elif self.feature_aggregation == 'attention_pool_2d':
            self.attention_pool_2d = AttentionPool2d(
                spacial_dim=feature_map_shape[0],
                embed_dim=feature_dim,
                num_heads=feature_dim // 64,
                output_dim=feature_dim
            )
        logger.info(
            "number of parameters: %e", sum(p.numel() for p in self.parameters())
        )

    def aggregate_feature(self, feature):
        if self.model_name.startswith('vit'):
            assert self.feature_aggregation is None # vit uses the CLS token
            return feature[:, 0, :]
        
        # resnet
        assert len(feature.shape) == 4
        if self.feature_aggregation == 'attention_pool_2d':
            return self.attention_pool_2d(feature)

        feature = torch.flatten(feature, start_dim=-2) # B, 512, 7*7
        feature = torch.transpose(feature, 1, 2) # B, 7*7, 512

        if self.feature_aggregation == 'avg':
            return torch.mean(feature, dim=[1])
        elif self.feature_aggregation == 'max':
            return torch.amax(feature, dim=[1])
        elif self.feature_aggregation == 'soft_attention':
            weight = self.attention(feature)
            return torch.sum(feature * weight, dim=1)
        elif self.feature_aggregation == 'spatial_embedding':
            return torch.mean(feature * self.spatial_embedding, dim=1)
        elif self.feature_aggregation == 'transformer':
            zero_feature = torch.zeros(feature.shape[0], 1, feature.shape[-1], device=feature.device)
            if self.position_embedding.device != feature.device:
                self.position_embedding = self.position_embedding.to(feature.device)
            feature_with_pos_embedding = torch.concat([zero_feature, feature], dim=1) + self.position_embedding
            feature_output = self.aggregation_transformer(feature_with_pos_embedding)
            return feature_output[:, 0]
        else:
            assert self.feature_aggregation is None
            return feature

    def forward(self, obs_dict):
        # Apply training augmentation if in training mode
        if self.training and self.train_image_augmentation is not None:
            augmented = self.train_image_augmentation.apply(obs_dict)
            obs_dict = {**obs_dict, **augmented}

        features = list()
        batch_size = next(iter(obs_dict.values())).shape[0]
        
        # Group keys by modality type
        rgb_keys = [k for k in self.rgb_keys if k in obs_dict]
        affordance_keys = [k for k in self.affordance_keys if k in obs_dict]
        depth_keys = [k for k in self.depth_keys if k in obs_dict]
        
        # Handle concatenated inputs based on configuration
        if rgb_keys and affordance_keys and not depth_keys:
            # RGB + Affordance concatenation
            rgb_key = rgb_keys[0]
            affordance_key = affordance_keys[0]
            
            rgb = obs_dict[rgb_key]
            affordance = obs_dict[affordance_key]
            
            # Handle dimensions
            if rgb.dim() == 5:
                B, T = rgb.shape[:2]
                rgb = rgb.reshape(B*T, *rgb.shape[2:])
                affordance = affordance.reshape(B*T, *affordance.shape[2:])
            else:
                B = rgb.shape[0]
                T = 1 if rgb.dim() == 4 else rgb.shape[1]
            
            # Apply transforms
            if not self.training:
                rgb = self.key_transform_map[rgb_key](rgb)
                affordance = self.key_transform_map[affordance_key](affordance)
            
            # Apply normalization to RGB
            if self.use_vision_norm:
                rgb = self.model_normalization_transform(rgb)
            
            # Concatenate along channel dimension: [B*T, 3, H, W] + [B*T, 1, H, W] -> [B*T, 4, H, W]
            combined_input = torch.cat([rgb, affordance], dim=1)
            
            # Process through model
            raw_feature = self.key_model_map[rgb_key](combined_input)
            feature = self.aggregate_feature(raw_feature)
            features.append(feature.reshape(B, -1))
            
        elif affordance_keys and depth_keys and not rgb_keys:
            # Affordance + Depth concatenation
            affordance_key = affordance_keys[0]
            depth_key = depth_keys[0]
            
            affordance = obs_dict[affordance_key]
            depth = obs_dict[depth_key]
            
            # Handle dimensions
            if affordance.dim() == 5:
                B, T = affordance.shape[:2]
                affordance = affordance.reshape(B*T, *affordance.shape[2:])
                depth = depth.reshape(B*T, *depth.shape[2:])
            else:
                B = affordance.shape[0]
                T = 1 if affordance.dim() == 4 else affordance.shape[1]
            
            # Apply transforms
            if not self.training:
                affordance = self.key_transform_map[affordance_key](affordance)
                depth = self.key_transform_map[depth_key](depth)
            
            # Concatenate along channel dimension: [B*T, 1, H, W] + [B*T, 1, H, W] -> [B*T, 2, H, W]
            combined_input = torch.cat([affordance, depth], dim=1)
            
            # Process through model
            raw_feature = self.key_model_map[affordance_key](combined_input)
            feature = self.aggregate_feature(raw_feature)
            features.append(feature.reshape(B, -1))
            
        else:
            # Process individual modalities separately (no concatenation)
            # Process RGB inputs
            for key in rgb_keys:
                img = obs_dict[key]
                if img.dim() == 5:
                    B, T = img.shape[:2]
                    assert B == batch_size
                    assert tuple(img.shape[2:]) == self.key_shape_map[key]
                    img = img.reshape(B*T, *img.shape[2:])
                else:
                    B = img.shape[0]
                    T = 1 if img.dim() == 4 else img.shape[1]
                if not self.training:
                    img = self.key_transform_map[key](img)
                if self.use_vision_norm:
                    img = self.model_normalization_transform(img)
                img = img.float()
                raw_feature = self.key_model_map[key](img)
                feature = self.aggregate_feature(raw_feature)
                features.append(feature.reshape(B, -1))

            # Process affordance inputs
            for key in affordance_keys:
                affordance = obs_dict[key]
                if affordance.dim() == 5:
                    B, T = affordance.shape[:2]
                    assert B == batch_size
                    assert tuple(affordance.shape[2:]) == self.key_shape_map[key]
                    affordance = affordance.reshape(B*T, *affordance.shape[2:])
                else:
                    B = affordance.shape[0]
                    T = 1 if affordance.dim() == 4 else affordance.shape[1]
                affordance = affordance.float()
                if not self.training:
                    affordance = self.key_transform_map[key](affordance)
                affordance = affordance.float()
                raw_feature = self.key_model_map[key](affordance)
                feature = self.aggregate_feature(raw_feature)
                features.append(feature.reshape(B, -1))

            # Process depth inputs
            for key in depth_keys:
                map_data = obs_dict[key]
                if map_data.dim() == 5:
                    B, T = map_data.shape[:2]
                    assert B == batch_size
                    assert tuple(map_data.shape[2:]) == self.key_shape_map[key]
                    map_data = map_data.reshape(B*T, *map_data.shape[2:])
                else:
                    B = map_data.shape[0]
                    T = 1 if map_data.dim() == 4 else map_data.shape[1]
                map_data = map_data.float()
                if not self.training:
                    map_data = self.key_transform_map[key](map_data)
                map_data = map_data.float()
                raw_feature = self.key_model_map[key](map_data)
                feature = self.aggregate_feature(raw_feature)
                features.append(feature.reshape(B, -1))

        # process lowdim input
        for key in self.low_dim_keys:
            data = obs_dict[key]
            B, T = data.shape[:2]
            assert B == batch_size
            assert data.shape[2:] == self.key_shape_map[key]
            data = data.float()  # Ensure float32
            features.append(data.reshape(B, -1))  # Always [B, T*D]
        
        # concatenate all features
        result = torch.cat(features, dim=-1)

        return result
    
    def get_rgb_params(self):
        """Get parameters for RGB encoders."""
        params = []
        for key in self.rgb_keys:
            params.extend(list(self.key_model_map[key].parameters()))
        return params

    def get_affordance_params(self):
        """Get parameters for affordance encoders."""
        # When concatenated with RGB, parameters are already included
        return []

    def get_depth_params(self):
        """Get parameters for depth encoders."""
        # When concatenated with RGB, parameters are already included  
        return []

    @torch.no_grad()
    def output_shape(self):
        example_obs_dict = dict()
        obs_shape_meta = self.shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            shape = tuple(attr['shape'])
            this_obs = torch.zeros(
                (1, attr['horizon']) + shape, 
                dtype=self.dtype,
                device=self.device)
            example_obs_dict[key] = this_obs
        example_output = self.forward(example_obs_dict)
        assert len(example_output.shape) == 2
        assert example_output.shape[0] == 1
        
        return example_output.shape


if __name__=='__main__':
    timm_obs_encoder = TimmObsEncoder(
        shape_meta=None,
        model_name='resnet18.a1_in1k',
        pretrained=False,
        global_pool='',
        eval_transforms=None
    )
