"""
Advanced decoder architectures for DINOv3-based affordance models.
Includes FPN, attention-based, and multi-resolution decoders.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Dict, Any
import math


class FeaturePyramidDecoder(nn.Module):
    """
    Feature Pyramid Network decoder for multi-scale affordance prediction.
    Excellent for detecting affordances at different scales.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pyramid_levels: List[int] = [256, 128, 64, 32],
        fpn_channels: int = 256,
        use_panoptic_fusion: bool = True,
        attention_type: str = "none"  # "none", "spatial", "channel"
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.pyramid_levels = pyramid_levels
        self.fpn_channels = fpn_channels
        self.use_panoptic_fusion = use_panoptic_fusion

        # Lateral connections - project encoder features to FPN channels
        self.lateral_convs = nn.ModuleList()
        for i, channels in enumerate([in_channels] + pyramid_levels[:-1]):
            self.lateral_convs.append(
                nn.Sequential(
                    nn.Conv2d(channels, fpn_channels, kernel_size=1),
                    nn.BatchNorm2d(fpn_channels),
                    nn.ReLU(inplace=True)
                )
            )

        # Top-down pathway
        self.fpn_convs = nn.ModuleList()
        for i in range(len(pyramid_levels)):
            self.fpn_convs.append(
                nn.Sequential(
                    nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(fpn_channels),
                    nn.ReLU(inplace=True)
                )
            )

        # Attention modules for each FPN level
        if attention_type != "none":
            self.attention_modules = nn.ModuleList()
            for i in range(len(pyramid_levels)):
                if attention_type == "spatial":
                    self.attention_modules.append(SpatialAttention(fpn_channels))
                elif attention_type == "channel":
                    self.attention_modules.append(ChannelAttention(fpn_channels))
        else:
            self.attention_modules = None

        # Output heads for each pyramid level
        self.output_heads = nn.ModuleList()
        for i in range(len(pyramid_levels)):
            head_channels = [
                fpn_channels,
                fpn_channels // 2,
                fpn_channels // 4,
                out_channels
            ]
            layers = []
            for j in range(len(head_channels) - 1):
                layers.extend([
                    nn.Conv2d(head_channels[j], head_channels[j+1], kernel_size=3, padding=1),
                    nn.BatchNorm2d(head_channels[j+1]) if j < len(head_channels) - 2 else nn.Identity(),
                    nn.ReLU(inplace=True) if j < len(head_channels) - 2 else nn.Identity()
                ])
            self.output_heads.append(nn.Sequential(*layers))

        # Panoptic fusion (if enabled)
        if use_panoptic_fusion:
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(out_channels * len(pyramid_levels), out_channels * 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels * 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through FPN decoder.

        Args:
            x: Input features [B, C, H, W]

        Returns:
            Dictionary with multi-scale outputs and fused prediction
        """
        # Build feature pyramid
        pyramid_features = []
        current_features = x

        # Process each level
        for i, (lateral_conv, fpn_conv) in enumerate(zip(self.lateral_convs, self.fpn_convs)):
            # Apply lateral connection
            if i == 0:
                lateral_features = lateral_conv(current_features)
            else:
                # Upsample previous level and add
                upsampled = F.interpolate(
                    pyramid_features[-1],
                    scale_factor=2,
                    mode='nearest'
                )
                current_features = F.interpolate(
                    current_features,
                    size=upsampled.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
                lateral_features = lateral_conv(current_features) + upsampled

            # Apply FPN convolution
            fpn_features = fpn_conv(lateral_features)

            # Apply attention if enabled
            if self.attention_modules is not None:
                fpn_features = self.attention_modules[i](fpn_features)

            pyramid_features.append(fpn_features)

        # Generate outputs for each level
        multi_scale_outputs = []
        for i, (features, head) in enumerate(zip(pyramid_features, self.output_heads)):
            output = head(features)
            # Resize to target resolution (highest level)
            if i < len(pyramid_features) - 1:
                target_size = pyramid_features[-1].shape[-2:]
                output = F.interpolate(output, size=target_size, mode='bilinear', align_corners=False)
            multi_scale_outputs.append(output)

        # Fuse multi-scale outputs
        if self.use_panoptic_fusion:
            fused_features = torch.cat(multi_scale_outputs, dim=1)
            final_output = self.fusion_conv(fused_features)
        else:
            # Simple average fusion
            final_output = torch.stack(multi_scale_outputs).mean(dim=0)

        return {
            'final_output': final_output,
            'multi_scale_outputs': multi_scale_outputs,
            'pyramid_features': pyramid_features
        }


class SpatialAttention(nn.Module):
    """Spatial attention module for focusing on relevant regions."""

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


class ChannelAttention(nn.Module):
    """Channel attention module for focusing on relevant feature channels."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class AttentionBasedDecoder(nn.Module):
    """
    Attention-based decoder with self-attention and cross-attention mechanisms.
    Excellent for focusing on relevant spatial regions for affordance prediction.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_decoder_layers: int = 4,
        use_self_attention: bool = True,
        use_cross_attention: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.use_self_attention = use_self_attention
        self.use_cross_attention = use_cross_attention

        # Input projection
        self.input_proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)

        # Positional encoding
        self.pos_encoding = PositionalEncoding2D(hidden_dim)

        # Self-attention layers
        if use_self_attention:
            self.self_attention_layers = nn.ModuleList([
                SelfAttentionBlock(hidden_dim, num_heads, dropout)
                for _ in range(num_decoder_layers)
            ])

        # Cross-attention layers (if goal conditioning is needed)
        if use_cross_attention:
            self.cross_attention_layers = nn.ModuleList([
                CrossAttentionBlock(hidden_dim, num_heads, dropout)
                for _ in range(num_decoder_layers)
            ])

        # Feed-forward layers
        self.ff_layers = nn.ModuleList([
            FeedForwardBlock(hidden_dim, hidden_dim * 4, dropout)
            for _ in range(num_decoder_layers)
        ])

        # Output layers
        self.output_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim // 2, out_channels, kernel_size=1)
            )
            for _ in range(num_decoder_layers)
        ])

        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Conv2d(out_channels * num_decoder_layers, out_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through attention-based decoder.

        Args:
            x: Input features [B, C, H, W]
            memory: Optional memory tensor for cross-attention [B, C, H, W]

        Returns:
            Dictionary with final output and intermediate outputs
        """
        # Project input
        features = self.input_proj(x)

        # Add positional encoding
        pos_encoding = self.pos_encoding(features)
        features = features + pos_encoding

        # Store intermediate outputs
        intermediate_outputs = []
        current_features = features

        # Process through decoder layers
        for i, (ff_layer, output_layer) in enumerate(zip(self.ff_layers, self.output_layers)):
            # Self-attention
            if self.use_self_attention and i < len(self.self_attention_layers):
                current_features = self.self_attention_layers[i](current_features)

            # Cross-attention
            if self.use_cross_attention and memory is not None and i < len(self.cross_attention_layers):
                current_features = self.cross_attention_layers[i](current_features, memory)

            # Feed-forward
            current_features = ff_layer(current_features)

            # Generate output for this layer
            layer_output = output_layer(current_features)
            intermediate_outputs.append(layer_output)

        # Fuse all intermediate outputs
        if len(intermediate_outputs) > 1:
            fused_features = torch.cat(intermediate_outputs, dim=1)
            final_output = self.fusion_layer(fused_features)
        else:
            final_output = intermediate_outputs[0]

        return {
            'final_output': final_output,
            'intermediate_outputs': intermediate_outputs,
            'final_features': current_features
        }


class SelfAttentionBlock(nn.Module):
    """Self-attention block for spatial feature refinement."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ff = FeedForwardBlock(hidden_dim, hidden_dim * 4, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Reshape for attention: [B, H*W, C]
        x_flat = x.view(B, C, H * W).transpose(1, 2)

        # Self-attention
        attn_out, _ = self.self_attn(x_flat, x_flat, x_flat)
        x_flat = x_flat + attn_out
        x_flat = self.norm1(x_flat)

        # Feed-forward
        ff_out = self.ff(x_flat)
        x_flat = x_flat + ff_out
        x_flat = self.norm2(x_flat)

        # Reshape back: [B, C, H, W]
        return x_flat.transpose(1, 2).view(B, C, H, W)


class CrossAttentionBlock(nn.Module):
    """Cross-attention block for goal conditioning."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ff = FeedForwardBlock(hidden_dim, hidden_dim * 4, dropout)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        B, C, H, W = query.shape

        # Reshape for attention
        query_flat = query.view(B, C, H * W).transpose(1, 2)
        kv_flat = key_value.view(B, C, H * W).transpose(1, 2)

        # Cross-attention
        attn_out, _ = self.cross_attn(query_flat, kv_flat, kv_flat)
        query_flat = query_flat + attn_out
        query_flat = self.norm1(query_flat)

        # Feed-forward
        ff_out = self.ff(query_flat)
        query_flat = query_flat + ff_out
        query_flat = self.norm2(query_flat)

        # Reshape back
        return query_flat.transpose(1, 2).view(B, C, H, W)


class FeedForwardBlock(nn.Module):
    """Feed-forward block with residual connection."""

    def __init__(self, hidden_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PositionalEncoding2D(nn.Module):
    """2D positional encoding for attention mechanisms."""

    def __init__(self, channels: int, height: int = 64, width: int = 64):
        super().__init__()
        self.channels = channels
        self.height = height
        self.width = width

        # Create positional encoding
        pe = torch.zeros(channels, height, width)
        y_position = torch.arange(0, height).unsqueeze(1).float()
        x_position = torch.arange(0, width).unsqueeze(0).float()

        div_term = torch.exp(torch.arange(0, channels, 2).float() *
                           -(math.log(10000.0) / channels))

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


class HRNetStyleDecoder(nn.Module):
    """
    High-Resolution Network style decoder that maintains multiple resolution streams.
    Excellent for preserving fine spatial details in affordance prediction.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stages: List[int] = [32, 64, 128, 256],
        multi_scale_fusion: bool = True,
        use_attention: bool = True
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.multi_scale_fusion = multi_scale_fusion

        # Initial branches at different resolutions
        self.branches = nn.ModuleList()
        current_channels = in_channels

        for i, stage_channels in enumerate(stages):
            # Create branch at current resolution
            branch = nn.Sequential(
                self._make_layer(current_channels, stage_channels, num_blocks=2),
                self._make_layer(stage_channels, stage_channels, num_blocks=2)
            )
            self.branches.append(branch)
            current_channels = stage_channels

        # Multi-resolution fusion modules
        if multi_scale_fusion:
            self.fusion_modules = nn.ModuleList()
            for i in range(len(stages)):
                fusion_stage = nn.ModuleList()
                for j in range(len(stages)):
                    if i != j:
                        # Fusion from stage j to stage i
                        if j > i:  # Higher resolution to lower resolution
                            fusion_layer = nn.Sequential(
                                nn.Conv2d(stages[j], stages[i], kernel_size=3, stride=2**(j-i), padding=1),
                                nn.BatchNorm2d(stages[i]),
                                nn.ReLU(inplace=True)
                            )
                        else:  # Lower resolution to higher resolution
                            fusion_layer = nn.Sequential(
                                nn.ConvTranspose2d(stages[j], stages[i], kernel_size=2**(i-j), stride=2**(i-j), padding=0),
                                nn.BatchNorm2d(stages[i]),
                                nn.ReLU(inplace=True)
                            )
                    else:
                        fusion_layer = nn.Identity()
                    fusion_stage.append(fusion_layer)
                self.fusion_modules.append(fusion_stage)

        # Attention modules for each resolution
        if use_attention:
            self.attention_modules = nn.ModuleList([
                nn.Sequential(
                    ChannelAttention(channels),
                    SpatialAttention(channels)
                )
                for channels in stages
            ])
        else:
            self.attention_modules = None

        # Output heads for each resolution
        self.output_heads = nn.ModuleList()
        for channels in stages:
            self.output_heads.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
                    nn.BatchNorm2d(channels // 2),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(channels // 2, out_channels, kernel_size=1)
                )
            )

        # Final fusion layer
        self.final_fusion = nn.Sequential(
            nn.Conv2d(out_channels * len(stages), out_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)
        )

    def _make_layer(self, in_channels: int, out_channels: int, num_blocks: int = 2) -> nn.Sequential:
        """Create a basic residual layer."""
        layers = []
        for i in range(num_blocks):
            if i == 0 and in_channels != out_channels:
                layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
                layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.ReLU(inplace=True))
            else:
                layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
                layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through HRNet-style decoder.

        Args:
            x: Input features [B, C, H, W]

        Returns:
            Dictionary with multi-resolution outputs and fused prediction
        """
        # Initial processing through branches
        multi_resolution_features = []
        current_features = x

        for i, branch in enumerate(self.branches):
            # Downsample input for higher stages
            if i > 0:
                current_features = F.avg_pool2d(current_features, kernel_size=2, stride=2)

            branch_features = branch(current_features)
            multi_resolution_features.append(branch_features)

        # Multi-resolution fusion
        if self.multi_scale_fusion:
            fused_features = []
            for i, fusion_stage in enumerate(self.fusion_modules):
                # Collect features from all resolutions for current resolution
                resolution_features = []
                for j, (features, fusion_layer) in enumerate(zip(multi_resolution_features, fusion_stage)):
                    fused = fusion_layer(features)
                    resolution_features.append(fused)

                # Sum all contributions
                fused_resolution = sum(resolution_features)
                fused_features.append(fused_resolution)

            multi_resolution_features = fused_features

        # Apply attention
        if self.attention_modules is not None:
            for i, (features, attention) in enumerate(zip(multi_resolution_features, self.attention_modules)):
                multi_resolution_features[i] = attention(features)

        # Generate outputs for each resolution
        multi_scale_outputs = []
        target_size = multi_resolution_features[-1].shape[-2:]  # Highest resolution

        for features, head in zip(multi_resolution_features, self.output_heads):
            output = head(features)
            # Resize to target resolution
            if output.shape[-2:] != target_size:
                output = F.interpolate(output, size=target_size, mode='bilinear', align_corners=False)
            multi_scale_outputs.append(output)

        # Fuse all resolution outputs
        fused_features = torch.cat(multi_scale_outputs, dim=1)
        final_output = self.final_fusion(fused_features)

        return {
            'final_output': final_output,
            'multi_scale_outputs': multi_scale_outputs,
            'multi_resolution_features': multi_resolution_features
        }


class TransformerDecoder(nn.Module):
    """
    Pure transformer-based decoder for affordance prediction.
    Treats spatial features as sequences and applies transformer blocks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        use_positional_encoding: bool = True
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.d_model = d_model
        self.use_positional_encoding = use_positional_encoding

        # Input projection
        self.input_proj = nn.Conv2d(in_channels, d_model, kernel_size=1)

        # Positional encoding
        if use_positional_encoding:
            self.pos_encoding = PositionalEncoding2D(d_model)

        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Conv2d(d_model, d_model // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 2, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through transformer decoder.

        Args:
            x: Input features [B, C, H, W]
            memory: Optional memory tensor for cross-attention

        Returns:
            Output predictions [B, out_channels, H, W]
        """
        B, C, H, W = x.shape

        # Project input
        features = self.input_proj(x)  # [B, d_model, H, W]

        # Add positional encoding
        if self.use_positional_encoding:
            pos_encoding = self.pos_encoding(features)
            features = features + pos_encoding

        # Reshape for transformer: [B, H*W, d_model]
        seq_features = features.view(B, self.d_model, H * W).transpose(1, 2)

        # Prepare memory for cross-attention
        if memory is not None:
            memory_proj = self.input_proj(memory)
            memory_seq = memory_proj.view(B, self.d_model, H * W).transpose(1, 2)
        else:
            memory_seq = seq_features

        # Apply transformer decoder
        decoded_features = self.transformer_decoder(seq_features, memory_seq)

        # Reshape back to spatial format
        decoded_spatial = decoded_features.transpose(1, 2).view(B, self.d_model, H, W)

        # Generate output
        output = self.output_proj(decoded_spatial)

        return output


def create_decoder(
    decoder_type: str,
    in_channels: int,
    out_channels: int,
    **kwargs
) -> nn.Module:
    """
    Factory function to create different types of decoders.

    Args:
        decoder_type: Type of decoder ('fpn', 'attention', 'hrnet', 'transformer', 'simple')
        in_channels: Number of input channels
        out_channels: Number of output channels
        **kwargs: Additional arguments for specific decoder types

    Returns:
        Decoder module
    """
    if decoder_type == 'fpn':
        return FeaturePyramidDecoder(in_channels, out_channels, **kwargs)
    elif decoder_type == 'attention':
        return AttentionBasedDecoder(in_channels, out_channels, **kwargs)
    elif decoder_type == 'hrnet':
        return HRNetStyleDecoder(in_channels, out_channels, **kwargs)
    elif decoder_type == 'transformer':
        return TransformerDecoder(in_channels, out_channels, **kwargs)
    elif decoder_type == 'simple':
        # Simple upsampling decoder for comparison
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1)
        )
    else:
        raise ValueError(f"Unknown decoder type: {decoder_type}")


# Test function
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test parameters
    batch_size = 2
    in_channels = 256
    out_channels = 2
    height, width = 56, 56

    # Test input
    x = torch.randn(batch_size, in_channels, height, width).to(device)

    # Test different decoders
    decoder_configs = {
        'fpn': {'pyramid_levels': [128, 64, 32], 'fpn_channels': 128},
        'attention': {'hidden_dim': 256, 'num_heads': 8, 'num_decoder_layers': 2},
        'hrnet': {'stages': [64, 128, 256], 'multi_scale_fusion': True},
        'transformer': {'d_model': 256, 'num_heads': 8, 'num_layers': 2},
        'simple': {}
    }

    for decoder_type, config in decoder_configs.items():
        print(f"\nTesting {decoder_type.upper()} decoder...")

        try:
            decoder = create_decoder(decoder_type, in_channels, out_channels, **config).to(device)

            with torch.no_grad():
                if decoder_type in ['attention', 'transformer']:
                    output = decoder(x)
                    if isinstance(output, dict):
                        output = output['final_output']
                else:
                    result = decoder(x)
                    output = result['final_output'] if isinstance(result, dict) else result

                print(f"  Input shape: {x.shape}")
                print(f"  Output shape: {output.shape}")

                # Count parameters
                total_params = sum(p.numel() for p in decoder.parameters())
                trainable_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
                print(f"  Total parameters: {total_params:,}")
                print(f"  Trainable parameters: {trainable_params:,}")

        except Exception as e:
            print(f"  Error testing {decoder_type}: {e}")
            continue