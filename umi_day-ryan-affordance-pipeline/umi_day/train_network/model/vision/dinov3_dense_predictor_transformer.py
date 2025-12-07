"""
DINOv3-based Dense Predictor Transformer for multi-primitive affordance prediction.
Uses frozen DINOv3 backbone with Dense Predictor Transformer decoder featuring
cross attention between current and goal image features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, List
import math

try:
    from transformers import AutoModel, AutoImageProcessor
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not available. DINOv3 models will not work.")


class DinoV3Encoder(nn.Module):
    """DINOv3 encoder with frozen weights for current and goal images."""

    def __init__(
        self,
        model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        freeze: bool = True,
        use_patch_tokens: bool = True,
        use_cls_token: bool = True,
        feature_layers: List[str] = None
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
            - 'spatial_features': Reshaped patch tokens [B, hidden_size, H', W']
        """
        # print(f"    🔍 DINOv3Encoder FORWARD:")
        # print(f"      - Input shape: {x.shape}")

        # Ensure input is in correct range and format
        if x.max() <= 1.0:
            x = x * 255.0  # Scale to [0, 255]

        # print(f"      - Scaled input range: [{x.min():.2f}, {x.max():.2f}]")

        # Process through DINOv3
        outputs = self.dinov3(pixel_values=x)
        # print(f"      - DINOv3 outputs keys: {list(outputs.keys())}")

        features = {}
        hidden_state = outputs.last_hidden_state  # [B, 1 + num_registers + num_patches, hidden_size]
        # print(f"      - Hidden state shape: {hidden_state.shape}")

        # Extract different token types
        cls_token = hidden_state[:, 0]  # [B, hidden_size]
        reg_tokens = hidden_state[:, 1:self.num_registers+1]  # [B, num_registers, hidden_size]
        patch_tokens = hidden_state[:, self.num_registers+1:]  # [B, num_patches, hidden_size]

        # print(f"      - CLS token shape: {cls_token.shape}")
        # print(f"      - Register tokens shape: {reg_tokens.shape}")
        # print(f"      - Patch tokens shape: {patch_tokens.shape}")

        if self.use_cls_token:
            features['cls_token'] = cls_token

        if self.use_patch_tokens:
            features['patch_tokens'] = patch_tokens
            features['reg_tokens'] = reg_tokens

            # Create spatial features from patch tokens
            batch_size = x.shape[0]
            h, w = self.get_output_shape(x.shape[-2:])
            # print(f"      - Output spatial dims: {h}x{w} (from input {x.shape[-2:]})")

            spatial_features = patch_tokens.view(batch_size, h, w, self.hidden_size)
            spatial_features = spatial_features.permute(0, 3, 1, 2)  # [B, C, H, W]
            features['spatial_features'] = spatial_features

            # print(f"      - Spatial features shape: {spatial_features.shape}")

        # print(f"      ✅ DINOv3Encoder FORWARD COMPLETE")

        return features


class DensePredictorTransformerBlock(nn.Module):
    """Dense Predictor Transformer block with cross attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_cross_attention: bool = True
    ):
        super().__init__()

        self.d_model = d_model
        self.use_cross_attention = use_cross_attention

        # Self-attention layer
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Cross-attention layer (for current-to-goal attention)
        if use_cross_attention:
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )

        # Feed-forward network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model) if use_cross_attention else None
        self.norm3 = nn.LayerNorm(d_model)

        # Dropout for residual connections
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout) if use_cross_attention else None
        self.dropout3 = nn.Dropout(dropout)

        # Activation
        self.activation = F.gelu if activation == "gelu" else F.relu

    def forward(
        self,
        query: torch.Tensor,
        key_value: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through transformer block.

        Args:
            query: Query tensor [B, N, C]
            key_value: Key/Value tensor for cross-attention [B, M, C]

        Returns:
            Output tensor [B, N, C]
        """
        # Self-attention
        attn_output, _ = self.self_attn(query, query, query)
        query = query + self.dropout1(attn_output)
        query = self.norm1(query)

        # Cross-attention (current attends to goal)
        if self.use_cross_attention and key_value is not None:
            cross_attn_output, _ = self.cross_attn(query, key_value, key_value)
            query = query + self.dropout2(cross_attn_output)
            query = self.norm2(query)

        # Feed-forward network
        ff_output = self.linear2(self.dropout(self.activation(self.linear1(query))))
        query = query + self.dropout3(ff_output)
        query = self.norm3(query)

        return query


class ProgressiveUpsamplingModule(nn.Module):
    """Progressive upsampling module for DPT-style dense prediction."""

    def __init__(self, in_channels: int, out_channels: int, target_size: Tuple[int, int], activation: str = "gelu", use_anti_aliasing: bool = True):
        super().__init__()
        self.target_size = target_size
        self.use_anti_aliasing = use_anti_aliasing

        # Get activation function based on string name
        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "silu":
            self.activation = nn.SiLU()
        elif activation == "mish":
            self.activation = nn.Mish()
        else:
            raise ValueError(f"Unknown activation function: {activation}")

        # Progressive upsampling stages with configurable activation
        self.stage1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2),
            nn.BatchNorm2d(in_channels // 2),
            self.activation,  # Configurable activation function
            nn.Conv2d(in_channels // 2, in_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels // 2),
            self.activation  # Configurable activation function
        )

        self.stage2 = nn.Sequential(
            nn.ConvTranspose2d(in_channels // 2, in_channels // 4, kernel_size=2, stride=2),
            nn.BatchNorm2d(in_channels // 4),
            self.activation,  # Configurable activation function
            nn.Conv2d(in_channels // 4, in_channels // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels // 4),
            self.activation  # Configurable activation function
        )

        self.stage3 = nn.Sequential(
            nn.ConvTranspose2d(in_channels // 4, in_channels // 8, kernel_size=2, stride=2),
            nn.BatchNorm2d(in_channels // 8),
            self.activation,  # Configurable activation function
            nn.Conv2d(in_channels // 8, in_channels // 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels // 8),
            self.activation  # Configurable activation function
        )

        # Final refinement with proper memory layout for DDP compatibility
        self.final_conv = nn.Sequential(
            nn.Conv2d(in_channels // 8, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            self.activation,  # Configurable activation function
            nn.Conv2d(64, out_channels, kernel_size=1, bias=True)  # Added bias and explicit layout
        )

    def forward(self, x: torch.Tensor, intermediate_features: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """
        Progressive upsampling with optional skip connections.

        Args:
            x: Input features [B, C, H, W]
            intermediate_features: Optional list of intermediate features for skip connections

        Returns:
            Upsampled features at target resolution
        """
        # Stage 1: 2x upsampling
        x = self.stage1(x)

        # Add intermediate features if provided (skip connections)
        if intermediate_features and len(intermediate_features) > 0:
            skip_feat = intermediate_features[-1]
            if x.shape[-2:] == skip_feat.shape[-2:]:
                x = x + skip_feat

        # Stage 2: 2x upsampling
        x = self.stage2(x)

        if intermediate_features and len(intermediate_features) > 1:
            skip_feat = intermediate_features[-2]
            if x.shape[-2:] == skip_feat.shape[-2:]:
                x = x + skip_feat

        # Stage 3: 2x upsampling
        x = self.stage3(x)

        # Final refinement and channel adjustment
        x = self.final_conv(x)

        # Resize to exact target size if needed
        if x.shape[-2:] != self.target_size:
            x = F.interpolate(x, size=self.target_size, mode='bilinear', align_corners=False)

        return x


class SpatialPositionalEncoding(nn.Module):
    """2D positional encoding for spatial features."""

    def __init__(self, d_model: int, height: int = 14, width: int = 14):
        super().__init__()
        self.d_model = d_model
        self.height = height
        self.width = width

        # Create positional encoding
        pe = torch.zeros(d_model, height, width)
        y_position = torch.arange(0, height).unsqueeze(1).float()
        x_position = torch.arange(0, width).unsqueeze(0).float()

        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                           -(math.log(10000.0) / d_model))

        pe[0::2, :, :] = torch.sin(y_position * div_term.view(-1, 1, 1))
        pe[1::2, :, :] = torch.cos(x_position * div_term.view(-1, 1, 1))

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        if h != self.height or w != self.width:
            # Interpolate positional encoding to match input size
            pe = F.interpolate(self.pe.unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
            return pe.squeeze(0)
        return self.pe


class DensePredictorTransformerDecoder(nn.Module):
    """
    Dense Predictor Transformer decoder with cross attention between current and goal features.
    Processes spatial features as sequences and applies transformer blocks with cross attention.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        d_model: int = 768,
        num_heads: int = 12,
        num_layers: int = 6,
        dim_feedforward: int = 3072,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_positional_encoding: bool = True,
        use_cross_attention: bool = True,
        multi_scale_output: bool = False,
        upsampling_activation: str = "gelu",
        use_anti_aliasing: bool = True
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.d_model = d_model
        self.use_positional_encoding = use_positional_encoding
        self.use_cross_attention = use_cross_attention
        self.multi_scale_output = multi_scale_output
        self.use_anti_aliasing = use_anti_aliasing

        # Input projection
        self.input_proj = nn.Conv2d(in_channels, d_model, kernel_size=1)

        # Positional encoding
        if use_positional_encoding:
            self.pos_encoding = SpatialPositionalEncoding(d_model)

        # Transformer decoder blocks
        self.transformer_blocks = nn.ModuleList([
            DensePredictorTransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                use_cross_attention=use_cross_attention
            )
            for _ in range(num_layers)
        ])

        # Progressive upsampling module for DPT-style dense prediction
        self.progressive_upsampling = ProgressiveUpsamplingModule(
            in_channels=d_model,
            out_channels=out_channels,
            target_size=(224, 224),  # Default target size, will be updated during forward pass
            activation=upsampling_activation,
            use_anti_aliasing=use_anti_aliasing
        )

        # Multi-scale output heads (if enabled) - now using progressive upsampling
        if multi_scale_output:
            self.multi_scale_upsampling = nn.ModuleList([
                ProgressiveUpsamplingModule(
                    in_channels=d_model,
                    out_channels=out_channels,
                    target_size=(224, 224),
                    activation=upsampling_activation,
                    use_anti_aliasing=use_anti_aliasing
                )
                for _ in range(num_layers)
            ])

            # Final fusion layer with configurable activation and DDP-compatible memory layout
            self.fusion_layer = nn.Sequential(
                nn.Conv2d(out_channels * num_layers, out_channels * 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels * 2),
                nn.GELU(),  # GeLU activation for better transformer compatibility
                nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=True)  # Added bias for better DDP compatibility
            )

        # Store output channels for later use
        self.out_channels = out_channels

    def forward(
        self,
        current_features: torch.Tensor,
        goal_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through dense predictor transformer decoder.

        Args:
            current_features: Current image features [B, C, H, W]
            goal_features: Goal image features [B, C, H, W] (optional)

        Returns:
            Dictionary with output predictions and intermediate features
        """
        batch_size, _, h, w = current_features.shape

        # print(f"      🔍 TransformerDecoder FORWARD:")
        # print(f"        - Current features shape: {current_features.shape}")
        # print(f"        - Goal features shape: {goal_features.shape if goal_features is not None else 'None'}")
        # print(f"        - Use cross attention: {self.use_cross_attention}")
        # print(f"        - Multi-scale output: {self.multi_scale_output}")

        # Project input features
        current_proj = self.input_proj(current_features)  # [B, d_model, H, W]
        # print(f"        - Current projection shape: {current_proj.shape}")

        # Add positional encoding
        if self.use_positional_encoding:
            pos_encoding = self.pos_encoding(current_proj)
            current_proj = current_proj + pos_encoding
            # print(f"        - Added positional encoding")

        # Project goal features if provided
        if goal_features is not None and self.use_cross_attention:
            goal_proj = self.input_proj(goal_features)
            if self.use_positional_encoding:
                goal_proj = goal_proj + pos_encoding
            # print(f"        - Goal projection shape: {goal_proj.shape}")
        else:
            goal_proj = None

        # Reshape for transformer processing
        current_seq = current_proj.view(batch_size, self.d_model, h * w).transpose(1, 2)  # [B, H*W, d_model]
        # print(f"        - Current sequence shape: {current_seq.shape}")

        if goal_proj is not None:
            goal_seq = goal_proj.view(batch_size, self.d_model, h * w).transpose(1, 2)  # [B, H*W, d_model]
            # print(f"        - Goal sequence shape: {goal_seq.shape}")
        else:
            goal_seq = None

        # Process through transformer blocks
        current_features = current_seq
        intermediate_outputs = []

        for i, transformer_block in enumerate(self.transformer_blocks):
            # Apply transformer block with cross attention
            current_features = transformer_block(current_features, goal_seq)
            # print(f"        - Transformer block {i+1}/{len(self.transformer_blocks)}: output shape = {current_features.shape}")

            # Generate intermediate output if multi-scale output is enabled
            if self.multi_scale_output:
                # Reshape back to spatial format - store features for progressive upsampling
                intermediate_spatial = current_features.transpose(1, 2).view(batch_size, self.d_model, h, w)
                intermediate_outputs.append(intermediate_spatial)
                # Note: We'll apply progressive upsampling later, not here

        # Reshape back to spatial format
        final_features = current_features.transpose(1, 2).view(batch_size, self.d_model, h, w)
        # print(f"        - Final features shape: {final_features.shape}")

        # Update target size based on input size
        target_size = (h * 16, w * 16)  # Assuming 16x total upsampling from patch to pixel level
        self.progressive_upsampling.target_size = target_size

        # Generate final output using progressive upsampling
        if self.multi_scale_output:
            # Generate outputs from each transformer layer using progressive upsampling
            intermediate_upsampled = []
            for i, intermediate_feat in enumerate(intermediate_outputs):
                # Update target size for this upsampling module
                self.multi_scale_upsampling[i].target_size = target_size
                upsampled = self.multi_scale_upsampling[i](intermediate_feat)
                intermediate_upsampled.append(upsampled)

            # Fuse all upsampled intermediate outputs
            fused_features = torch.cat(intermediate_upsampled, dim=1)
            final_output = self.fusion_layer(fused_features)
            # print(f"        - Fused intermediate outputs shape: {fused_features.shape}")
        else:
            # Use progressive upsampling for final output
            final_output = self.progressive_upsampling(final_features)
            # print(f"        - Progressive upsampling input shape: {final_features.shape}")

        # print(f"        - Final output shape: {final_output.shape}")
        # print(f"        ✅ TransformerDecoder FORWARD COMPLETE")

        return {
            'final_output': final_output,
            'final_features': final_features,
            'intermediate_outputs': intermediate_outputs if intermediate_outputs else None
        }


class DinoV3DensePredictorTransformer(nn.Module):
    """
    Complete DINOv3-based Dense Predictor Transformer for multi-primitive affordance prediction.

    Architecture:
    - Input: RGB current image (HxWx3) + RGB goal image (HxWx3)
    - Encoder: DINOv3 frozen backbone, processes current and goal separately
    - Decoder: Dense Predictor Transformer with cross attention between current and goal features
    - Output: Affordance Heatmap with multiple primitives (HxWxN)
    """

    def __init__(
        self,
        in_channels: int = 6,  # RGB current + RGB goal
        out_channels: int = 2,  # Number of primitives
        dinov3_model: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        d_model: int = 768,
        num_heads: int = 12,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 3072,
        dropout: float = 0.1,
        input_size: Tuple[int, int] = (224, 224),
        freeze_dinov3: bool = True,
        use_positional_encoding: bool = True,
        use_cross_attention: bool = True,
        multi_scale_output: bool = False,
        feature_fusion_strategy: str = "concat",  # "concat", "add", "attention"
        activation: str = "gelu",  # Transformer activation
        upsampling_activation: str = "gelu"  # Upsampling activation
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_size = input_size
        self.feature_fusion_strategy = feature_fusion_strategy
        self.upsampling_activation = upsampling_activation

        # DINOv3 encoder (shared for current and goal images)
        self.dinov3_encoder = DinoV3Encoder(
            model_name=dinov3_model,
            freeze=freeze_dinov3,
            use_patch_tokens=True,
            use_cls_token=True
        )

        # Get feature dimensions
        self.patch_size = self.dinov3_encoder.patch_size
        self.patch_dims = self.dinov3_encoder.get_output_shape(input_size)
        self.feature_dim = self.dinov3_encoder.hidden_size

        # Feature fusion for combining current and goal features
        if feature_fusion_strategy == "concat":
            self.feature_fusion = nn.Conv2d(self.feature_dim * 2, d_model, kernel_size=1)
        elif feature_fusion_strategy == "add":
            self.feature_fusion = nn.Identity()  # Simple addition
        elif feature_fusion_strategy == "attention":
            self.feature_fusion = nn.Sequential(
                nn.Conv2d(self.feature_dim * 2, d_model, kernel_size=1),
                nn.BatchNorm2d(d_model),
                nn.GELU(),  # GeLU activation for better transformer compatibility
                SpatialAttention(d_model)
            )
        else:
            raise ValueError(f"Unknown feature fusion strategy: {feature_fusion_strategy}")

        # Dense Predictor Transformer decoder
        self.transformer_decoder = DensePredictorTransformerDecoder(
            in_channels=d_model,
            out_channels=out_channels,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            use_positional_encoding=use_positional_encoding,
            use_cross_attention=use_cross_attention,
            multi_scale_output=multi_scale_output,
            upsampling_activation=upsampling_activation
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize decoder weights with DDP-compatible memory layout."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                # Use kaiming initialization with appropriate nonlinearity for activation function
                if self.upsampling_activation == "gelu":
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')  # GeLU works well with relu init
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity=self.upsampling_activation)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    # Ensure bias is contiguous for DDP compatibility
                    if hasattr(m.bias, 'data'):
                        m.bias.data = m.bias.data.contiguous()
                # Ensure weight tensor is contiguous
                if hasattr(m.weight, 'data'):
                    m.weight.data = m.weight.data.contiguous()
            elif isinstance(m, nn.Linear):
                # For linear layers in transformers, use xavier initialization
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    # Ensure bias is contiguous for DDP compatibility
                    if hasattr(m.bias, 'data'):
                        m.bias.data = m.bias.data.contiguous()
                # Ensure weight tensor is contiguous
                if hasattr(m.weight, 'data'):
                    m.weight.data = m.weight.data.contiguous()
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
                # Ensure BatchNorm parameters are contiguous
                if hasattr(m.weight, 'data'):
                    m.weight.data = m.weight.data.contiguous()
                if hasattr(m.bias, 'data'):
                    m.bias.data = m.bias.data.contiguous()
                if hasattr(m, 'running_mean') and hasattr(m.running_mean, 'data'):
                    m.running_mean.data = m.running_mean.data.contiguous()
                if hasattr(m, 'running_var') and hasattr(m.running_var, 'data'):
                    m.running_var.data = m.running_var.data.contiguous()

    def _split_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split concatenated input into current and goal images."""
        if self.in_channels == 6:  # RGB current + RGB goal
            current_img = x[:, :3]
            goal_img = x[:, 3:6]
        # elif self.in_channels == 2:  # Depth current + Depth goal
        #     current_img = x[:, :1]
        #     goal_img = x[:, 1:2]
        # elif self.in_channels == 8:  # RGBD current + RGBD goal
        #     current_img = x[:, :4]
        #     goal_img = x[:, 4:8]
        else:
            raise ValueError(f"Unsupported in_channels: {self.in_channels}")

        return current_img, goal_img

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the complete network.

        Args:
            x: Input tensor [B, C, H, W] concatenated current + goal images

        Returns:
            Affordance predictions [B, out_channels, H, W]
        """
        batch_size, _, input_h, input_w = x.shape

        # 🔍 INPUT SHAPE DEBUG
        # print(f"🔍 DINOv3DPT FORWARD DEBUG:")
        # print(f"  - Input shape: {x.shape} (B={batch_size}, C={x.shape[1]}, H={input_h}, W={input_w})")
        # print(f"  - in_channels: {self.in_channels}, out_channels: {self.out_channels}")

        # Split input into current and goal
        current_img, goal_img = self._split_input(x)
        # print(f"  - Current image shape: {current_img.shape}")
        # print(f"  - Goal image shape: {goal_img.shape}")

        # Extract DINOv3 features for both current and goal images
        current_features = self.dinov3_encoder(current_img)
        goal_features = self.dinov3_encoder(goal_img)

        # print(f"  - Current features keys: {list(current_features.keys())}")
        # print(f"  - Goal features keys: {list(goal_features.keys())}")

        # Get spatial features from patch tokens
        current_spatial = current_features['spatial_features']  # [B, C, H', W']
        goal_spatial = goal_features['spatial_features']  # [B, C, H', W']

        # print(f"  - Current spatial features shape: {current_spatial.shape}")
        # print(f"  - Goal spatial features shape: {goal_spatial.shape}")

        # Fuse current and goal features
        if self.feature_fusion_strategy == "add":
            fused_features = current_spatial + goal_spatial
            # print(f"  - Feature fusion: ADD")
        else:
            # Concatenate or attention-based fusion
            combined_features = torch.cat([current_spatial, goal_spatial], dim=1)
            fused_features = self.feature_fusion(combined_features)
            # print(f"  - Feature fusion: {self.feature_fusion_strategy.upper()}")
            # print(f"  - Combined features shape: {combined_features.shape}")

        # print(f"  - Fused features shape: {fused_features.shape}")

        # Apply Dense Predictor Transformer decoder
        decoder_output = self.transformer_decoder(
            current_features=fused_features,
            goal_features=goal_spatial if self.transformer_decoder.use_cross_attention else None
        )

        # print(f"  - Decoder output keys: {list(decoder_output.keys())}")

        # Get final output from decoder (progressive upsampling already applied)
        final_output = decoder_output['final_output']
        # print(f"  - Decoder final output shape: {final_output.shape}")

        # Progressive upsampling should already handle the resizing, but double-check
        if final_output.shape[-2:] != (input_h, input_w):
            # This should rarely happen, but handle edge cases
            # print(f"  - Final adjustment: resizing from {final_output.shape[-2:]} to {(input_h, input_w)}")
            final_output = F.interpolate(
                final_output,
                size=(input_h, input_w),
                mode='bicubic',  # Use bicubic for final refinement
                align_corners=False
            )

        # print(f"  - Final output shape: {final_output.shape}")
        # print(f"  ✅ DINOv3DPT FORWARD COMPLETE\n")

        return final_output


class SpatialAttention(nn.Module):
    """Spatial attention module for feature fusion."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.conv(x)
        return x * attention


def test_dinov3_dense_predictor_transformer():
    """Test the DINOv3 Dense Predictor Transformer model."""
    if not TRANSFORMERS_AVAILABLE:
        print("Transformers not available, skipping test")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test model configurations
    test_configs = [
        {
            'name': 'Standard DPT',
            'config': {
                'in_channels': 6,
                'out_channels': 2,
                'num_decoder_layers': 6,
                'use_cross_attention': True,
                'multi_scale_output': False
            }
        },
        {
            'name': 'Lightweight DPT',
            'config': {
                'in_channels': 6,
                'out_channels': 2,
                'num_decoder_layers': 3,
                'use_cross_attention': True,
                'multi_scale_output': False
            }
        },
        {
            'name': 'Multi-scale DPT',
            'config': {
                'in_channels': 6,
                'out_channels': 2,
                'num_decoder_layers': 4,
                'use_cross_attention': True,
                'multi_scale_output': True
            }
        }
    ]

    for test_config in test_configs:
        print(f"\nTesting {test_config['name']}...")

        model = DinoV3DensePredictorTransformer(
            input_size=(224, 224),
            **test_config['config']
        ).to(device)

        # Test input
        x = torch.randn(2, 6, 224, 224).to(device)

        with torch.no_grad():
            output = model(x)
            print(f"Input shape: {x.shape}")
            print(f"Output shape: {output.shape}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

            # Test different fusion strategies
            if test_config['name'] == 'Standard DPT':
                for fusion_strategy in ['concat', 'add', 'attention']:
                    print(f"\n  Testing fusion strategy: {fusion_strategy}")
                    model.feature_fusion_strategy = fusion_strategy
                    # Reinitialize fusion modules
                    if fusion_strategy == "add":
                        model.feature_fusion = nn.Identity()
                    elif fusion_strategy == "attention":
                        model.feature_fusion = nn.Sequential(
                            nn.Conv2d(model.feature_dim * 2, model.d_model, kernel_size=1),
                            nn.BatchNorm2d(model.d_model),
                            nn.ReLU(inplace=True),
                            SpatialAttention(model.d_model)
                        )

                    with torch.no_grad():
                        output_fusion = model(x)
                        print(f"    Output shape: {output_fusion.shape}")


if __name__ == "__main__":
    test_dinov3_dense_predictor_transformer()