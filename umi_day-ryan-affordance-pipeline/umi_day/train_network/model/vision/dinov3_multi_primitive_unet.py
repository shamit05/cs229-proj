"""
DINOv3-based U-Net for multi-primitive affordance prediction.
Uses pretrained DINOv3 as encoder with goal image conditioning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import math

try:
    from transformers import AutoModel, AutoImageProcessor
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not available. DINOv3 models will not work.")


class DinoV3FeatureExtractor(nn.Module):
    """DINOv3 feature extractor with frozen weights."""

    def __init__(
        self,
        model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        freeze: bool = True,
        feature_layers: list = None,
        use_patch_tokens: bool = True,
        use_cls_token: bool = True
    ):
        super().__init__()

        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers library required for DINOv3. Install with: pip install transformers")

        self.model_name = model_name
        self.use_patch_tokens = use_patch_tokens
        self.use_cls_token = use_cls_token

        # Load DINOv3 model
        self.dinov3 = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.processor = AutoImageProcessor.from_pretrained(model_name)

        # Freeze weights if requested
        if freeze:
            for param in self.dinov3.parameters():
                param.requires_grad = False

        # Get feature dimensions
        self.hidden_size = self.dinov3.config.hidden_size
        self.patch_size = self.dinov3.config.patch_size
        self.num_registers = getattr(self.dinov3.config, 'num_register_tokens', 4)

        # Default feature layers to extract
        if feature_layers is None:
            self.feature_layers = ['last_hidden_state']
        else:
            self.feature_layers = feature_layers

    def get_output_shape(self, input_size: Tuple[int, int]) -> Tuple[int, int]:
        """Calculate output spatial dimensions for given input size."""
        h, w = input_size
        patch_h = h // self.patch_size
        patch_w = w // self.patch_size
        return (patch_h, patch_w)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract features from DINOv3.

        Args:
            x: Input tensor [B, C, H, W] in range [0, 1]

        Returns:
            Dictionary with features:
            - 'cls_token': CLS token features [B, hidden_size]
            - 'patch_tokens': Patch tokens [B, num_patches, hidden_size]
            - 'reg_tokens': Register tokens [B, num_registers, hidden_size]
        """
        # Ensure input is in correct range and format
        if x.max() <= 1.0:
            x = x * 255.0  # Scale to [0, 255]

        # Process through DINOv3
        outputs = self.dinov3(pixel_values=x)

        features = {}
        hidden_state = outputs.last_hidden_state  # [B, 1 + num_registers + num_patches, hidden_size]

        # Extract different token types
        cls_token = hidden_state[:, 0]  # [B, hidden_size]
        reg_tokens = hidden_state[:, 1:self.num_registers+1]  # [B, num_registers, hidden_size]
        patch_tokens = hidden_state[:, self.num_registers+1:]  # [B, num_patches, hidden_size]

        if self.use_cls_token:
            features['cls_token'] = cls_token

        if self.use_patch_tokens:
            features['patch_tokens'] = patch_tokens
            features['reg_tokens'] = reg_tokens

        return features


class FeatureFusionModule(nn.Module):
    """Fuse current and goal image features for goal conditioning."""

    def __init__(
        self,
        feature_dim: int,
        fusion_type: str = "concat",
        hidden_dim: Optional[int] = None
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.fusion_type = fusion_type

        if fusion_type == "concat":
            self.output_dim = feature_dim * 2
        elif fusion_type == "add":
            self.output_dim = feature_dim
        elif fusion_type == "attention":
            self.output_dim = feature_dim
            hidden_dim = hidden_dim or feature_dim // 4
            self.query_proj = nn.Linear(feature_dim, hidden_dim)
            self.key_proj = nn.Linear(feature_dim, hidden_dim)
            self.value_proj = nn.Linear(feature_dim, hidden_dim)
            self.output_proj = nn.Linear(hidden_dim, feature_dim)
        elif fusion_type == "cross_attention":
            self.output_dim = feature_dim
            hidden_dim = hidden_dim or feature_dim // 4
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=feature_dim,
                num_heads=8,
                dropout=0.1,
                batch_first=True
            )
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")

    def forward(
        self,
        current_features: torch.Tensor,
        goal_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse current and goal features.

        Args:
            current_features: [B, ...] current image features
            goal_features: [B, ...] goal image features

        Returns:
            Fused features [B, ...]
        """
        if self.fusion_type == "concat":
            return torch.cat([current_features, goal_features], dim=-1)

        elif self.fusion_type == "add":
            return current_features + goal_features

        elif self.fusion_type == "attention":
            # Self-attention between current and goal
            batch_size = current_features.shape[0]

            # Reshape for attention if needed
            curr_shape = current_features.shape
            goal_shape = goal_features.shape

            current_flat = current_features.view(batch_size, -1, self.feature_dim)
            goal_flat = goal_features.view(batch_size, -1, self.feature_dim)

            # Concatenate along sequence dimension
            combined = torch.cat([current_flat, goal_flat], dim=1)  # [B, 2*seq_len, feature_dim]

            # Apply attention
            q = self.query_proj(combined)
            k = self.key_proj(combined)
            v = self.value_proj(combined)

            # Scaled dot-product attention
            scores = torch.bmm(q, k.transpose(-2, -1)) / math.sqrt(self.feature_dim)
            attn_weights = F.softmax(scores, dim=-1)
            attn_output = torch.bmm(attn_weights, v)

            # Project back
            fused = self.output_proj(attn_output)

            # Reshape back to original spatial dimensions if needed
            if len(curr_shape) > 2:
                fused = fused.view(batch_size, *curr_shape[1:-1], self.feature_dim)

            return fused

        elif self.fusion_type == "cross_attention":
            # Cross-attention: current attends to goal
            batch_size = current_features.shape[0]

            # Reshape for attention
            curr_shape = current_features.shape
            curr_flat = current_features.view(batch_size, -1, self.feature_dim)
            goal_flat = goal_features.view(batch_size, -1, self.feature_dim)

            # Apply cross-attention
            attn_output, _ = self.cross_attn(
                query=curr_flat,
                key=goal_flat,
                value=goal_flat
            )

            # Reshape back
            if len(curr_shape) > 2:
                attn_output = attn_output.view(batch_size, *curr_shape[1:])

            return attn_output


class DinoV3MultiPrimitiveUnet(nn.Module):
    """
    DINOv3-based U-Net for multi-primitive affordance prediction with goal conditioning.

    Uses DINOv3 as frozen encoder and builds a lightweight decoder with skip connections.
    """

    def __init__(
        self,
        in_channels: int = 6,  # RGB current + RGB goal
        out_channels: int = 2,  # Number of primitives
        dinov3_model: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        feature_fusion: str = "concat",
        decoder_channels: list = [512, 256, 128, 64, 32],
        use_patch_features: bool = True,
        use_cls_features: bool = True,
        input_size: Tuple[int, int] = (224, 224),
        freeze_dinov3: bool = True
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_size = input_size
        self.use_patch_features = use_patch_features
        self.use_cls_features = use_cls_features

        # DINOv3 feature extractor
        self.dinov3_extractor = DinoV3FeatureExtractor(
            model_name=dinov3_model,
            freeze=freeze_dinov3,
            use_patch_tokens=use_patch_features,
            use_cls_token=use_cls_features
        )

        # Calculate patch dimensions
        self.patch_size = self.dinov3_extractor.patch_size
        self.patch_dims = self.dinov3_extractor.get_output_shape(input_size)
        self.feature_dim = self.dinov3_extractor.hidden_size

        # Feature fusion modules for goal conditioning
        if use_patch_features:
            self.patch_fusion = FeatureFusionModule(
                self.feature_dim,
                fusion_type=feature_fusion
            )
            patch_fusion_dim = self.patch_fusion.output_dim
        else:
            patch_fusion_dim = 0

        if use_cls_features:
            self.cls_fusion = FeatureFusionModule(
                self.feature_dim,
                fusion_type=feature_fusion
            )
            cls_fusion_dim = self.cls_fusion.output_dim
        else:
            cls_fusion_dim = 0

        # Project fused features to decoder space
        total_fusion_dim = patch_fusion_dim + cls_fusion_dim
        self.feature_proj = nn.Sequential(
            nn.Linear(total_fusion_dim, decoder_channels[0]),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(decoder_channels[0], decoder_channels[0]),
            nn.GELU()
        )

        # Spatial reconstruction from patch tokens
        if use_patch_features:
            self.spatial_reconstruct = nn.Sequential(
                nn.Linear(patch_fusion_dim, decoder_channels[0]),
                nn.GELU()
            )

        # Decoder layers
        self.decoder = nn.ModuleList()
        in_ch = decoder_channels[0]

        for out_ch in decoder_channels[1:]:
            self.decoder.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
                    nn.BatchNorm2d(out_ch),
                    nn.GELU(),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.GELU(),
                    nn.Dropout2d(0.1)
                )
            )
            in_ch = out_ch

        # Final convolution
        self.final_conv = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, out_channels, kernel_size=1)
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize decoder weights."""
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

    def _reconstruct_spatial_features(
        self,
        patch_features: torch.Tensor,
        target_size: Tuple[int, int]
    ) -> torch.Tensor:
        """Reconstruct spatial features from patch tokens."""
        batch_size = patch_features.shape[0]
        patch_h, patch_w = self.patch_dims

        # Reshape patch tokens to spatial grid
        spatial_features = patch_features.view(batch_size, patch_h, patch_w, -1)
        spatial_features = spatial_features.permute(0, 3, 1, 2)  # [B, C, H, W]

        # Upsample to target size
        if spatial_features.shape[-2:] != target_size:
            spatial_features = F.interpolate(
                spatial_features,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )

        return spatial_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor [B, C, H, W] concatenated current + goal images

        Returns:
            Affordance predictions [B, out_channels, H, W]
        """
        batch_size, _, input_h, input_w = x.shape

        # Split input into current and goal
        current_img, goal_img = self._split_input(x)

        # Extract DINOv3 features
        current_features = self.dinov3_extractor(current_img)
        goal_features = self.dinov3_extractor(goal_img)

        # Fuse features based on configuration
        fused_features = []

        if self.use_patch_features:
            # Fuse patch tokens
            fused_patch = self.patch_fusion(
                current_features['patch_tokens'],
                goal_features['patch_tokens']
            )

            # Reconstruct spatial features
            spatial_features = self._reconstruct_spatial_features(
                fused_patch,
                (input_h // 4, input_w // 4)  # Start with quarter resolution
            )

            # Process through spatial reconstruction
            spatial_features = self.spatial_reconstruct(
                spatial_features.permute(0, 2, 3, 1)
            ).permute(0, 3, 1, 2)

            fused_features.append(spatial_features)

        if self.use_cls_features:
            # Fuse CLS tokens
            fused_cls = self.cls_fusion(
                current_features['cls_token'],
                goal_features['cls_token']
            )

            # Expand CLS features to spatial dimensions
            cls_spatial = fused_cls.view(batch_size, -1, 1, 1)
            cls_spatial = cls_spatial.expand(-1, -1, input_h // 4, input_w // 4)

            fused_features.append(cls_spatial)

        # Combine all features
        if len(fused_features) > 1:
            combined_features = torch.cat(fused_features, dim=1)
        else:
            combined_features = fused_features[0]

        # Apply decoder
        x = combined_features
        for decoder_block in self.decoder:
            x = decoder_block(x)

        # Final convolution
        output = self.final_conv(x)

        # Ensure output matches input spatial dimensions
        if output.shape[-2:] != (input_h, input_w):
            output = F.interpolate(
                output,
                size=(input_h, input_w),
                mode='bilinear',
                align_corners=False
            )

        return output


class DinoV3MultiPrimitiveUnetLight(nn.Module):
    """Lightweight version of DINOv3-based affordance model."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 2,
        dinov3_model: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        feature_fusion: str = "concat",
        decoder_channels: list = [256, 128, 64, 32],
        input_size: Tuple[int, int] = (224, 224),
        freeze_dinov3: bool = True
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_size = input_size

        # Use only patch features for lightweight version
        self.dinov3_extractor = DinoV3FeatureExtractor(
            model_name=dinov3_model,
            freeze=freeze_dinov3,
            use_patch_tokens=True,
            use_cls_token=False
        )

        self.patch_size = self.dinov3_extractor.patch_size
        self.patch_dims = self.dinov3_extractor.get_output_shape(input_size)
        self.feature_dim = self.dinov3_extractor.hidden_size

        # Simple patch fusion
        self.patch_fusion = FeatureFusionModule(
            self.feature_dim,
            fusion_type=feature_fusion
        )

        # Lightweight decoder
        self.decoder = nn.Sequential(
            # First upsampling
            nn.ConvTranspose2d(self.patch_fusion.output_dim, decoder_channels[0], 4, stride=2, padding=1),
            nn.BatchNorm2d(decoder_channels[0]),
            nn.ReLU(inplace=True),

            # Second upsampling
            nn.ConvTranspose2d(decoder_channels[0], decoder_channels[1], 4, stride=2, padding=1),
            nn.BatchNorm2d(decoder_channels[1]),
            nn.ReLU(inplace=True),

            # Third upsampling
            nn.ConvTranspose2d(decoder_channels[1], decoder_channels[2], 4, stride=2, padding=1),
            nn.BatchNorm2d(decoder_channels[2]),
            nn.ReLU(inplace=True),

            # Final upsampling
            nn.ConvTranspose2d(decoder_channels[2], decoder_channels[3], 4, stride=2, padding=1),
            nn.BatchNorm2d(decoder_channels[3]),
            nn.ReLU(inplace=True),

            # Output layer
            nn.Conv2d(decoder_channels[3], out_channels, 1)
        )

    def _split_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split concatenated input into current and goal images."""
        if self.in_channels == 6:
            current_img = x[:, :3]
            goal_img = x[:, 3:6]
        elif self.in_channels == 2:
            current_img = x[:, :1]
            goal_img = x[:, 1:2]
        elif self.in_channels == 8:
            current_img = x[:, :4]
            goal_img = x[:, 4:8]
        else:
            raise ValueError(f"Unsupported in_channels: {self.in_channels}")

        return current_img, goal_img

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        batch_size, _, input_h, input_w = x.shape

        # Split input
        current_img, goal_img = self._split_input(x)

        # Extract features
        current_features = self.dinov3_extractor(current_img)
        goal_features = self.dinov3_extractor(goal_img)

        # Fuse patch features
        fused_patch = self.patch_fusion(
            current_features['patch_tokens'],
            goal_features['patch_tokens']
        )

        # Reshape to spatial grid
        patch_h, patch_w = self.patch_dims
        spatial_features = fused_patch.view(batch_size, patch_h, patch_w, -1)
        spatial_features = spatial_features.permute(0, 3, 1, 2)

        # Apply decoder
        output = self.decoder(spatial_features)

        # Resize to match input
        if output.shape[-2:] != (input_h, input_w):
            output = F.interpolate(
                output,
                size=(input_h, input_w),
                mode='bilinear',
                align_corners=False
            )

        return output


def test_dinov3_model():
    """Test the DINOv3-based model."""
    if not TRANSFORMERS_AVAILABLE:
        print("Transformers not available, skipping test")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test full model
    print("Testing DinoV3MultiPrimitiveUnet...")
    model = DinoV3MultiPrimitiveUnet(
        in_channels=6,
        out_channels=2,
        input_size=(224, 224)
    ).to(device)

    # Test input
    x = torch.randn(2, 6, 224, 224).to(device)

    with torch.no_grad():
        output = model(x)
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Test lightweight model
    print("\nTesting DinoV3MultiPrimitiveUnetLight...")
    light_model = DinoV3MultiPrimitiveUnetLight(
        in_channels=6,
        out_channels=2,
        input_size=(224, 224)
    ).to(device)

    with torch.no_grad():
        output = light_model(x)
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Model parameters: {sum(p.numel() for p in light_model.parameters()):,}")
        print(f"Trainable parameters: {sum(p.numel() for p in light_model.parameters() if p.requires_grad):,}")


if __name__ == "__main__":
    test_dinov3_model()