"""
Advanced DINOv3-based U-Net for multi-primitive affordance prediction.
Integrates multiple decoder architectures for improved performance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any

try:
    from .dinov3_multi_primitive_unet import DinoV3FeatureExtractor, FeatureFusionModule
    from .advanced_decoders import create_decoder
except ImportError:
    # Fallback for direct import
    try:
        from dinov3_multi_primitive_unet import DinoV3FeatureExtractor, FeatureFusionModule
        from advanced_decoders import create_decoder
    except ImportError:
        print("Warning: Could not import dependencies. Some features may not work.")


class AdvancedDinoV3MultiPrimitiveUnet(nn.Module):
    """
    Advanced DINOv3-based U-Net with multiple decoder options.

    Features:
    - Multiple decoder architectures (FPN, Attention, HRNet, Transformer)
    - Multi-scale feature processing
    - Advanced goal conditioning
    - Configurable attention mechanisms
    """

    def __init__(
        self,
        in_channels: int = 6,  # RGB current + RGB goal
        out_channels: int = 2,  # Number of primitives
        dinov3_model: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        decoder_type: str = "fpn",  # 'fpn', 'attention', 'hrnet', 'transformer', 'simple'
        feature_fusion: str = "concat",  # 'concat', 'add', 'attention', 'cross_attention'
        decoder_config: Optional[Dict[str, Any]] = None,
        use_multi_scale_features: bool = True,
        use_hierarchical_features: bool = True,
        input_size: Tuple[int, int] = (224, 224),
        freeze_dinov3: bool = True,
        feature_dim: int = 256  # Dimension for feature projection
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_size = input_size
        self.decoder_type = decoder_type
        self.use_multi_scale_features = use_multi_scale_features
        self.use_hierarchical_features = use_hierarchical_features

        # DINOv3 feature extractor
        self.dinov3_extractor = DinoV3FeatureExtractor(
            model_name=dinov3_model,
            freeze=freeze_dinov3,
            use_patch_tokens=True,
            use_cls_token=True
        )

        # Get DINOv3 properties
        self.patch_size = self.dinov3_extractor.patch_size
        self.patch_dims = self.dinov3_extractor.get_output_shape(input_size)
        self.dinov3_dim = self.dinov3_extractor.hidden_size

        # Feature projection layers
        self.patch_proj = nn.Sequential(
            nn.Linear(self.dinov3_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, feature_dim)
        )

        self.cls_proj = nn.Sequential(
            nn.Linear(self.dinov3_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, feature_dim)
        )

        # Multi-scale feature extraction
        if use_multi_scale_features:
            self.multi_scale_extractor = MultiScaleFeatureExtractor(
                feature_dim,
                num_scales=4,
                use_pyramid=True
            )
            decoder_input_dim = self.multi_scale_extractor.output_dim
        else:
            decoder_input_dim = feature_dim

        # Feature fusion for goal conditioning
        self.patch_fusion = FeatureFusionModule(
            feature_dim,
            fusion_type=feature_fusion
        )

        self.cls_fusion = FeatureFusionModule(
            feature_dim,
            fusion_type=feature_fusion
        )

        # Spatial reconstruction
        self.spatial_reconstruct = SpatialReconstructionModule(
            feature_dim,
            target_channels=decoder_input_dim,
            patch_dims=self.patch_dims
        )

        # Advanced decoder
        decoder_config = decoder_config or self._get_default_decoder_config(decoder_type)
        self.decoder = create_decoder(
            decoder_type=decoder_type,
            in_channels=decoder_input_dim,
            out_channels=out_channels,
            **decoder_config
        )

        # Optional refinement network
        self.refinement_net = RefinementNetwork(out_channels, out_channels)

        self._initialize_weights()

    def _get_default_decoder_config(self, decoder_type: str) -> Dict[str, Any]:
        """Get default configuration for each decoder type."""
        configs = {
            'fpn': {
                'pyramid_levels': [256, 128, 64, 32],
                'fpn_channels': 256,
                'use_panoptic_fusion': True,
                'attention_type': 'spatial'
            },
            'attention': {
                'hidden_dim': 256,
                'num_heads': 8,
                'num_decoder_layers': 4,
                'use_self_attention': True,
                'use_cross_attention': True
            },
            'hrnet': {
                'stages': [64, 128, 256],
                'multi_scale_fusion': True,
                'use_attention': True
            },
            'transformer': {
                'd_model': 256,
                'num_heads': 8,
                'num_layers': 4,
                'dim_feedforward': 1024,
                'use_positional_encoding': True
            },
            'simple': {}
        }
        return configs.get(decoder_type, {})

    def _initialize_weights(self):
        """Initialize weights for trainable layers."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _split_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split concatenated input into current and goal images."""
        if self.in_channels == 6:  # RGB current + RGB goal
            current_img = x[:, :3]
            goal_img = x[:, 3:6]
        elif self.in_channels == 2:  # Depth current + Depth goal
            current_img = x[:, :1]
            goal_img = x[:, 1:2]
        elif self.in_channels == 8:  # RGBD current + RGBD goal
            current_img = x[:, :4]
            goal_img = x[:, 4:8]
        else:
            raise ValueError(f"Unsupported in_channels: {self.in_channels}")

        return current_img, goal_img

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor [B, C, H, W] concatenated current + goal images

        Returns:
            Dictionary with predictions and intermediate features
        """
        batch_size, _, input_h, input_w = x.shape

        # Split input into current and goal
        current_img, goal_img = self._split_input(x)

        # Extract DINOv3 features
        current_features = self.dinov3_extractor(current_img)
        goal_features = self.dinov3_extractor(goal_img)

        # Project features
        current_patch = self.patch_proj(current_features['patch_tokens'])
        goal_patch = self.patch_proj(goal_features['patch_tokens'])

        current_cls = self.cls_proj(current_features['cls_token'])
        goal_cls = self.cls_proj(goal_features['cls_token'])

        # Fuse features for goal conditioning
        fused_patch = self.patch_fusion(current_patch, goal_patch)
        fused_cls = self.cls_fusion(current_cls, goal_cls)

        # Reconstruct spatial features
        spatial_features = self.spatial_reconstruct(fused_patch, fused_cls, (input_h, input_w))

        # Extract multi-scale features if enabled
        if self.use_multi_scale_features:
            decoder_input = self.multi_scale_extractor(spatial_features)
        else:
            decoder_input = spatial_features

        # Apply decoder
        if self.decoder_type in ['attention', 'transformer']:
            # These decoders return tensors directly
            decoder_output = self.decoder(decoder_input)
            predictions = decoder_output
            decoder_info = {'decoder_type': self.decoder_type}
        else:
            # Other decoders return dictionaries
            decoder_result = self.decoder(decoder_input)
            if isinstance(decoder_result, dict):
                predictions = decoder_result['final_output']
                decoder_info = {k: v for k, v in decoder_result.items() if k != 'final_output'}
            else:
                predictions = decoder_result
                decoder_info = {}

        # Apply refinement if available
        if hasattr(self, 'refinement_net') and self.refinement_net is not None:
            predictions = self.refinement_net(predictions)

        # Ensure output matches input spatial dimensions
        if predictions.shape[-2:] != (input_h, input_w):
            predictions = F.interpolate(
                predictions,
                size=(input_h, input_w),
                mode='bilinear',
                align_corners=False
            )

        return {
            'predictions': predictions,
            'spatial_features': spatial_features,
            'decoder_info': decoder_info,
            'fused_patch_features': fused_patch,
            'fused_cls_features': fused_cls
        }


class MultiScaleFeatureExtractor(nn.Module):
    """Extract multi-scale features from spatial representations."""

    def __init__(self, in_channels: int, num_scales: int = 4, use_pyramid: bool = True):
        super().__init__()

        self.in_channels = in_channels
        self.num_scales = num_scales
        self.use_pyramid = use_pyramid

        if use_pyramid:
            # Feature pyramid network
            self.pyramid_convs = nn.ModuleList()
            for i in range(num_scales):
                out_channels = in_channels // (2 ** i)
                self.pyramid_convs.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )
                )
            self.output_dim = sum([in_channels // (2 ** i) for i in range(num_scales)])
        else:
            # Multi-scale pooling
            self.pool_scales = [1, 2, 4, 8]
            self.pool_convs = nn.ModuleList()
            for scale in self.pool_scales[:num_scales]:
                self.pool_convs.append(
                    nn.Sequential(
                        nn.AdaptiveAvgPool2d(scale),
                        nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
                        nn.BatchNorm2d(in_channels // 4),
                        nn.ReLU(inplace=True)
                    )
                )
            self.output_dim = in_channels + (in_channels // 4) * (num_scales - 1)

        # Fusion layer
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(self.output_dim, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract multi-scale features."""
        batch_size, channels, height, width = x.shape

        if self.use_pyramid:
            # Feature pyramid approach
            multi_scale_features = []
            current_features = x

            for i, conv in enumerate(self.pyramid_convs):
                if i > 0:
                    # Downsample previous features
                    current_features = F.avg_pool2d(current_features, kernel_size=2, stride=2)

                processed_features = conv(current_features)
                # Upsample to original resolution if needed
                if processed_features.shape[-2:] != (height, width):
                    processed_features = F.interpolate(
                        processed_features,
                        size=(height, width),
                        mode='bilinear',
                        align_corners=False
                    )
                multi_scale_features.append(processed_features)

            # Concatenate all scale features
            fused_features = torch.cat(multi_scale_features, dim=1)

        else:
            # Multi-scale pooling approach
            multi_scale_features = [x]  # Original features

            for pool_conv in self.pool_convs[1:]:
                pooled_features = pool_conv(x)
                # Upsample to original resolution
                upsampled_features = F.interpolate(
                    pooled_features,
                    size=(height, width),
                    mode='bilinear',
                    align_corners=False
                )
                multi_scale_features.append(upsampled_features)

            # Concatenate all features
            fused_features = torch.cat(multi_scale_features, dim=1)

        # Apply fusion
        output = self.fusion_conv(fused_features)

        return output


class SpatialReconstructionModule(nn.Module):
    """Reconstruct spatial features from patch and CLS tokens."""

    def __init__(self, patch_dim: int, target_channels: int, patch_dims: Tuple[int, int]):
        super().__init__()

        self.patch_dim = patch_dim
        self.target_channels = target_channels
        self.patch_dims = patch_dims

        # Patch token processing
        self.patch_conv = nn.Sequential(
            nn.Linear(patch_dim, target_channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(target_channels, target_channels)
        )

        # CLS token processing
        self.cls_conv = nn.Sequential(
            nn.Linear(patch_dim, target_channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(target_channels, target_channels)
        )

        # Spatial fusion
        self.spatial_fusion = nn.Sequential(
            nn.Conv2d(target_channels * 2, target_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(target_channels, target_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True)
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
        target_size: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Reconstruct spatial features.

        Args:
            patch_tokens: [B, num_patches, patch_dim]
            cls_token: [B, patch_dim]
            target_size: Target spatial size (H, W)

        Returns:
            Spatial features [B, target_channels, H, W]
        """
        batch_size = patch_tokens.shape[0]
        patch_h, patch_w = self.patch_dims

        # Process patch tokens
        processed_patches = self.patch_conv(patch_tokens)  # [B, num_patches, target_channels]

        # Reshape to spatial grid
        spatial_patches = processed_patches.view(batch_size, patch_h, patch_w, -1)
        spatial_patches = spatial_patches.permute(0, 3, 1, 2)  # [B, target_channels, patch_h, patch_w]

        # Process CLS token
        processed_cls = self.cls_conv(cls_token)  # [B, target_channels]

        # Expand CLS to spatial dimensions
        cls_spatial = processed_cls.view(batch_size, -1, 1, 1)
        cls_spatial = cls_spatial.expand(-1, -1, patch_h, patch_w)

        # Combine patch and CLS features
        combined_features = torch.cat([spatial_patches, cls_spatial], dim=1)

        # Apply spatial fusion
        fused_features = self.spatial_fusion(combined_features)

        # Upsample to target size
        if fused_features.shape[-2:] != target_size:
            fused_features = F.interpolate(
                fused_features,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )

        return fused_features


class RefinementNetwork(nn.Module):
    """Refinement network for final prediction improvement."""

    def __init__(self, in_channels: int, out_channels: int, num_layers: int = 2):
        super().__init__()

        layers = []
        current_channels = in_channels

        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(current_channels, current_channels // 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(current_channels // 2),
                nn.ReLU(inplace=True)
            ])
            current_channels = current_channels // 2

        layers.append(nn.Conv2d(current_channels, out_channels, kernel_size=1))

        self.refinement = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refinement(x)


# Factory function for easy model creation
def create_advanced_dinov3_model(
    model_type: str = "fpn",  # 'fpn', 'attention', 'hrnet', 'transformer', 'lightweight'
    in_channels: int = 6,
    out_channels: int = 2,
    input_size: Tuple[int, int] = (224, 224),
    **kwargs
) -> AdvancedDinoV3MultiPrimitiveUnet:
    """
    Factory function to create advanced DINOv3 models with different decoders.

    Args:
        model_type: Type of model/decoderto create
        in_channels: Number of input channels
        out_channels: Number of output channels
        input_size: Input image size
        **kwargs: Additional arguments

    Returns:
        Advanced DINOv3 model
    """

    # Predefined configurations for different model types
    model_configs = {
        'fpn': {
            'decoder_type': 'fpn',
            'feature_fusion': 'attention',
            'use_multi_scale_features': True,
            'decoder_config': {
                'pyramid_levels': [256, 128, 64, 32],
                'fpn_channels': 256,
                'use_panoptic_fusion': True,
                'attention_type': 'spatial'
            }
        },
        'attention': {
            'decoder_type': 'attention',
            'feature_fusion': 'cross_attention',
            'use_multi_scale_features': True,
            'decoder_config': {
                'hidden_dim': 256,
                'num_heads': 8,
                'num_decoder_layers': 4,
                'use_self_attention': True,
                'use_cross_attention': True
            }
        },
        'hrnet': {
            'decoder_type': 'hrnet',
            'feature_fusion': 'concat',
            'use_multi_scale_features': True,
            'decoder_config': {
                'stages': [64, 128, 256],
                'multi_scale_fusion': True,
                'use_attention': True
            }
        },
        'transformer': {
            'decoder_type': 'transformer',
            'feature_fusion': 'cross_attention',
            'use_multi_scale_features': False,
            'decoder_config': {
                'd_model': 256,
                'num_heads': 8,
                'num_layers': 4,
                'dim_feedforward': 1024
            }
        },
        'lightweight': {
            'decoder_type': 'simple',
            'feature_fusion': 'concat',
            'use_multi_scale_features': False,
            'decoder_config': {}
        }
    }

    config = model_configs.get(model_type, model_configs['fpn'])
    config.update(kwargs)

    return AdvancedDinoV3MultiPrimitiveUnet(
        in_channels=in_channels,
        out_channels=out_channels,
        input_size=input_size,
        **config
    )


# Test function
def test_advanced_models():
    """Test advanced DINOv3 models."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_types = ['fpn', 'attention', 'hrnet', 'transformer', 'lightweight']
    input_tensor = torch.randn(2, 6, 224, 224).to(device)

    for model_type in model_types:
        print(f"\nTesting {model_type.upper()} model...")

        try:
            model = create_advanced_dinov3_model(
                model_type=model_type,
                in_channels=6,
                out_channels=2,
                input_size=(224, 224)
            ).to(device)

            with torch.no_grad():
                output = model(input_tensor)

                if isinstance(output, dict):
                    predictions = output['predictions']
                    print(f"  Output keys: {list(output.keys())}")
                else:
                    predictions = output

                print(f"  Input shape: {input_tensor.shape}")
                print(f"  Output shape: {predictions.shape}")

                # Count parameters
                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f"  Total parameters: {total_params:,}")
                print(f"  Trainable parameters: {trainable_params:,}")

        except Exception as e:
            print(f"  Error testing {model_type}: {e}")
            continue


if __name__ == "__main__":
    test_advanced_models()