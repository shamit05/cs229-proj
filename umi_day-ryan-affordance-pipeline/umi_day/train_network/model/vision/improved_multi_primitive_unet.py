"""
Improved multi-primitive UNet architecture for affordance prediction.
Combines HRNet principles with advanced attention mechanisms and multi-scale fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import math


class ImprovedMultiPrimitiveUnet(nn.Module):
    """
    Improved U-Net for multi-primitive affordance prediction with:
    - Multi-resolution parallel processing (HRNet-inspired)
    - Advanced attention mechanisms (CBAM + Self-attention)
    - Dense connections and feature pyramid fusion
    - Atrous convolutions for multi-scale receptive fields

    Input: concatenated current view RGB + goal view RGB [6, H, W]
    Output: multi-channel affordance maps [num_primitives, H, W]
    """

    def __init__(
        self,
        in_channels: int = 6,  # 3 (current RGB) + 3 (goal RGB)
        out_channels: int = 2,  # Number of primitives
        base_channels: int = 64,
        depth: int = 4,
        dropout_rate: float = 0.1,
        use_attention: bool = True,
        use_multi_scale: bool = True,
        use_dense_connections: bool = True
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth
        self.use_attention = use_attention
        self.use_multi_scale = use_multi_scale
        self.use_dense_connections = use_dense_connections

        # Multi-resolution stem - process input at different scales simultaneously
        self.multi_res_stem = MultiResolutionStem(in_channels, base_channels)

        # Multi-resolution parallel processing blocks (HRNet-inspired)
        self.parallel_blocks = nn.ModuleList()
        current_channels_list = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]

        for i in range(depth):
            parallel_block = ParallelProcessingBlock(
                channels_list=current_channels_list[:i+1],
                dropout_rate=dropout_rate,
                use_attention=use_attention,
                use_dense_connections=use_dense_connections
            )
            self.parallel_blocks.append(parallel_block)

        # Feature Pyramid Fusion
        if use_multi_scale:
            self.feature_pyramid = FeaturePyramidFusion(
                channels_list=current_channels_list,
                fusion_channels=base_channels * 4
            )

        # Advanced bottleneck with atrous convolutions and self-attention
        bottleneck_channels = current_channels_list[-1] if not use_multi_scale else base_channels * 4
        self.bottleneck = AdvancedBottleneck(
            channels=bottleneck_channels,
            dropout_rate=dropout_rate,
            use_attention=use_attention
        )

        # Multi-scale decoder with progressive fusion
        self.decoder_blocks = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()

        # Decoder configuration
        decoder_channels = []
        current_channels = bottleneck_channels

        for i in range(depth):
            upsample_channels = max(current_channels // 2, base_channels)
            skip_channels = current_channels_list[-(i+1)] if not use_multi_scale else base_channels * (2 ** (depth - i - 1))

            # Upsampling
            self.upsample_blocks.append(
                nn.Sequential(
                    nn.ConvTranspose2d(current_channels, upsample_channels, kernel_size=2, stride=2),
                    nn.BatchNorm2d(upsample_channels),
                    nn.ReLU(inplace=True)
                )
            )

            # Decoder block with attention and dense connections
            decoder_in_channels = upsample_channels + skip_channels if i < depth - 1 or not use_multi_scale else upsample_channels
            self.decoder_blocks.append(
                AdvancedDecoderBlock(
                    in_channels=decoder_in_channels,
                    out_channels=upsample_channels,
                    dropout_rate=dropout_rate,
                    use_attention=use_attention,
                    use_dense_connections=use_dense_connections
                )
            )

            decoder_channels.append(upsample_channels)
            current_channels = upsample_channels

        # Final refinement layers
        self.final_refinement = nn.Sequential(
            nn.Conv2d(current_channels, current_channels // 2, 3, padding=1),
            nn.BatchNorm2d(current_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(current_channels // 2, current_channels // 4, 3, padding=1),
            nn.BatchNorm2d(current_channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate // 2),
            nn.Conv2d(current_channels // 4, out_channels, 1)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with multi-resolution processing.

        Args:
            x: Input tensor [B, 6, H, W] - concatenated current+goal RGB

        Returns:
            Output tensor [B, num_primitives, H, W] - multi-channel affordance maps
        """
        batch_size, _, height, width = x.shape

        # Multi-resolution stem processing
        multi_res_features = self.multi_res_stem(x)

        # Parallel processing through multiple resolutions
        current_features = multi_res_features
        for parallel_block in self.parallel_blocks:
            current_features = parallel_block(current_features)

        # Feature pyramid fusion
        if self.use_multi_scale:
            fused_features = self.feature_pyramid(current_features)
            current = fused_features
        else:
            current = current_features[-1]  # Use highest level features

        # Advanced bottleneck processing
        bottleneck = self.bottleneck(current)
        current = bottleneck

        # Multi-scale decoder with progressive fusion
        for i, (upsample_block, decoder_block) in enumerate(zip(self.upsample_blocks, self.decoder_blocks)):
            # Upsample current features
            current = upsample_block(current)

            # Get skip connection from encoder
            if i < len(current_features) - 1:
                skip_idx = len(current_features) - 2 - i
                skip_connection = current_features[skip_idx]

                # Resize if necessary
                if current.shape[-2:] != skip_connection.shape[-2:]:
                    current = F.interpolate(
                        current,
                        size=skip_connection.shape[-2:],
                        mode='bilinear',
                        align_corners=False
                    )

                # Concatenate skip connection
                current = torch.cat([current, skip_connection], dim=1)

            # Apply decoder block
            current = decoder_block(current)

        # Final refinement
        output = self.final_refinement(current)

        # Ensure output size matches input size
        if output.shape[-2:] != x.shape[-2:]:
            output = F.interpolate(
                output,
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

        return output


class MultiResolutionStem(nn.Module):
    """Multi-resolution stem for processing input at different scales."""

    def __init__(self, in_channels: int, base_channels: int):
        super().__init__()

        # Original resolution branch
        self.branch_full = nn.Sequential(
            nn.Conv2d(in_channels, base_channels // 4, 3, padding=1),
            nn.BatchNorm2d(base_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels // 4, base_channels // 2, 3, padding=1),
            nn.BatchNorm2d(base_channels // 2),
            nn.ReLU(inplace=True)
        )

        # Half resolution branch
        self.branch_half = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(in_channels, base_channels // 2, 3, padding=1),
            nn.BatchNorm2d(base_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels // 2, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # Quarter resolution branch
        self.branch_quarter = nn.Sequential(
            nn.AvgPool2d(4),
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )

        # Eighth resolution branch
        self.branch_eighth = nn.Sequential(
            nn.AvgPool2d(8),
            nn.Conv2d(in_channels, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        # Process at multiple resolutions
        full_res = self.branch_full(x)
        half_res = self.branch_half(x)
        quarter_res = self.branch_quarter(x)
        eighth_res = self.branch_eighth(x)

        return [full_res, half_res, quarter_res, eighth_res]


class ParallelProcessingBlock(nn.Module):
    """Parallel processing block for multi-resolution features (HRNet-inspired)."""

    def __init__(
        self,
        channels_list: List[int],
        dropout_rate: float = 0.1,
        use_attention: bool = True,
        use_dense_connections: bool = True
    ):
        super().__init__()

        self.num_resolutions = len(channels_list)
        self.use_attention = use_attention
        self.use_dense_connections = use_dense_connections

        # Processing blocks for each resolution
        self.processing_blocks = nn.ModuleList()
        for channels in channels_list:
            block = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout_rate),
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            )
            self.processing_blocks.append(block)

        # Cross-resolution fusion
        self.fusion_blocks = nn.ModuleList()
        for i in range(self.num_resolutions):
            fusion_block = CrossResolutionFusion(
                channels_list=channels_list,
                target_idx=i,
                dropout_rate=dropout_rate
            )
            self.fusion_blocks.append(fusion_block)

        # Attention blocks for each resolution
        if use_attention:
            self.attention_blocks = nn.ModuleList()
            for channels in channels_list:
                self.attention_blocks.append(CBAM(channels))

    def forward(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
        # Process each resolution
        processed_list = []
        for i, (features, processing_block) in enumerate(zip(x_list, self.processing_blocks)):
            processed = processing_block(features)
            processed_list.append(processed)

        # Cross-resolution fusion
        fused_list = []
        for i, fusion_block in enumerate(self.fusion_blocks):
            fused = fusion_block(processed_list)
            fused_list.append(fused)

        # Apply attention
        if self.use_attention:
            final_list = []
            for i, (features, attention_block) in enumerate(zip(fused_list, self.attention_blocks)):
                attended = attention_block(features)
                final_list.append(attended)
            return final_list

        return fused_list


class CrossResolutionFusion(nn.Module):
    """Cross-resolution fusion module."""

    def __init__(self, channels_list: List[int], target_idx: int, dropout_rate: float = 0.1):
        super().__init__()

        self.target_idx = target_idx
        self.target_channels = channels_list[target_idx]

        # Fusion layers for each resolution
        self.fusion_layers = nn.ModuleList()
        for i, channels in enumerate(channels_list):
            if i == target_idx:
                # Same resolution - direct connection
                self.fusion_layers.append(nn.Identity())
            else:
                # Different resolution - need to resize and adjust channels
                if i < target_idx:
                    # Higher resolution -> lower resolution (downsample)
                    layers = []
                    for _ in range(target_idx - i):
                        layers.extend([
                            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
                            nn.BatchNorm2d(channels),
                            nn.ReLU(inplace=True)
                        ])
                    # Final channel adjustment
                    layers.append(nn.Conv2d(channels, self.target_channels, 1))
                    self.fusion_layers.append(nn.Sequential(*layers))
                else:
                    # Lower resolution -> higher resolution (upsample)
                    layers = []
                    for _ in range(i - target_idx):
                        layers.extend([
                            nn.ConvTranspose2d(channels, channels // 2, kernel_size=2, stride=2),
                            nn.BatchNorm2d(channels // 2),
                            nn.ReLU(inplace=True)
                        ])
                        channels = channels // 2
                    # Final channel adjustment
                    layers.append(nn.Conv2d(channels, self.target_channels, 1))
                    self.fusion_layers.append(nn.Sequential(*layers))

        # Final fusion convolution
        total_channels = len(channels_list) * self.target_channels
        self.final_fusion = nn.Sequential(
            nn.Conv2d(total_channels, self.target_channels, 1),
            nn.BatchNorm2d(self.target_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate)
        )

    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        # Fuse features from all resolutions
        fused_features = []

        for i, (features, fusion_layer) in enumerate(zip(x_list, self.fusion_layers)):
            fused = fusion_layer(features)
            fused_features.append(fused)

        # Concatenate all fused features
        concatenated = torch.cat(fused_features, dim=1)

        # Final fusion
        output = self.final_fusion(concatenated)

        return output


class FeaturePyramidFusion(nn.Module):
    """Feature pyramid fusion for multi-scale features."""

    def __init__(self, channels_list: List[int], fusion_channels: int):
        super().__init__()

        # 1x1 convolutions to align channels
        self.channel_align = nn.ModuleList()
        for channels in channels_list:
            self.channel_align.append(
                nn.Conv2d(channels, fusion_channels // len(channels_list), 1)
            )

        # Multi-scale fusion
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(fusion_channels, fusion_channels, 3, padding=1),
            nn.BatchNorm2d(fusion_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(fusion_channels, fusion_channels, 3, padding=1),
            nn.BatchNorm2d(fusion_channels),
            nn.ReLU(inplace=True)
        )

        # Global context
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(fusion_channels, fusion_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(fusion_channels // 4, fusion_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        # Align channels and resize to target resolution (highest resolution)
        target_size = x_list[0].shape[-2:]
        aligned_features = []

        for i, (features, align_conv) in enumerate(zip(x_list, self.channel_align)):
            # Align channels
            aligned = align_conv(features)

            # Resize to target resolution
            if aligned.shape[-2:] != target_size:
                aligned = F.interpolate(aligned, size=target_size, mode='bilinear', align_corners=False)

            aligned_features.append(aligned)

        # Concatenate all features
        concatenated = torch.cat(aligned_features, dim=1)

        # Apply fusion convolution
        fused = self.fusion_conv(concatenated)

        # Apply global context
        global_context = self.global_context(fused)
        output = fused * global_context

        return output


class AdvancedBottleneck(nn.Module):
    """Advanced bottleneck with atrous convolutions and self-attention."""

    def __init__(self, channels: int, dropout_rate: float = 0.1, use_attention: bool = True):
        super().__init__()

        self.use_attention = use_attention

        # Atrous Spatial Pyramid Pooling (ASPP)
        self.aspp = AtrousSpatialPyramidPooling(channels, dropout_rate)

        # Self-attention for global context
        if use_attention:
            self.self_attention = SelfAttention2D(channels)

        # Refinement layers
        self.refinement = nn.Sequential(
            nn.Conv2d(channels * 2 if use_attention else channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ASPP processing
        aspp_out = self.aspp(x)

        if self.use_attention:
            # Self-attention
            attention_out = self.self_attention(aspp_out)

            # Concatenate and refine
            concatenated = torch.cat([aspp_out, attention_out], dim=1)
            output = self.refinement(concatenated)
        else:
            output = self.refinement(aspp_out)

        return output


class AtrousSpatialPyramidPooling(nn.Module):
    """Atrous Spatial Pyramid Pooling for multi-scale feature extraction."""

    def __init__(self, channels: int, dropout_rate: float = 0.1):
        super().__init__()

        # Different atrous rates for multi-scale receptive fields
        atrous_rates = [1, 3, 6, 12]

        self.aspp_branches = nn.ModuleList()
        for rate in atrous_rates:
            branch = nn.Sequential(
                nn.Conv2d(channels, channels // 4, 3, padding=rate, dilation=rate),
                nn.BatchNorm2d(channels // 4),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout_rate)
            )
            self.aspp_branches.append(branch)

        # Global average pooling branch
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True)
        )

        # Fusion convolution
        total_channels = len(atrous_rates) * (channels // 4) + (channels // 4)
        self.fusion = nn.Sequential(
            nn.Conv2d(total_channels, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ASPP branches
        aspp_features = []
        for branch in self.aspp_branches:
            aspp_features.append(branch(x))

        # Global branch
        global_features = self.global_branch(x)
        global_features = F.interpolate(global_features, size=x.shape[-2:], mode='bilinear', align_corners=False)

        # Concatenate all features
        all_features = aspp_features + [global_features]
        concatenated = torch.cat(all_features, dim=1)

        # Fusion
        output = self.fusion(concatenated)

        return output


class SelfAttention2D(nn.Module):
    """2D Self-attention mechanism."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()

        self.channels = channels
        self.reduction = reduction

        # Query, Key, Value projections
        self.query = nn.Conv2d(channels, channels // reduction, 1)
        self.key = nn.Conv2d(channels, channels // reduction, 1)
        self.value = nn.Conv2d(channels, channels, 1)

        # Output projection
        self.output = nn.Conv2d(channels, channels, 1)

        # Layer normalization
        self.norm = nn.GroupNorm(8, channels)

        # Learnable scaling parameter
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape

        # Generate query, key, value
        query = self.query(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        key = self.key(x).view(batch_size, -1, height * width)
        value = self.value(x).view(batch_size, -1, height * width)

        # Compute attention
        attention = torch.bmm(query, key)
        attention = F.softmax(attention, dim=-1)

        # Apply attention to value
        attended = torch.bmm(value, attention.permute(0, 2, 1))
        attended = attended.view(batch_size, channels, height, width)

        # Output projection and residual connection
        output = self.output(attended)
        output = self.norm(output)

        # Learnable residual scaling
        return self.gamma * output + x


class CBAM(nn.Module):
    """Convolutional Block Attention Module (CBAM)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()

        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel attention
        channel_att = self.channel_attention(x)
        x = x * channel_att

        # Spatial attention
        spatial_att_input = torch.cat([
            torch.mean(x, dim=1, keepdim=True),
            torch.max(x, dim=1, keepdim=True)[0]
        ], dim=1)
        spatial_att = self.spatial_attention(spatial_att_input)
        x = x * spatial_att

        return x


class AdvancedDecoderBlock(nn.Module):
    """Advanced decoder block with attention and dense connections."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_rate: float = 0.1,
        use_attention: bool = True,
        use_dense_connections: bool = True
    ):
        super().__init__()

        self.use_attention = use_attention
        self.use_dense_connections = use_dense_connections

        # Main convolution path
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout2d(dropout_rate)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout2d(dropout_rate)

        # Attention
        if use_attention:
            self.attention = CBAM(out_channels)

        # Dense connection
        if use_dense_connections:
            self.dense_conv = nn.Conv2d(in_channels, out_channels, 1)
            self.dense_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Store input for dense connection
        identity = x

        # Main path
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Dense connection
        if self.use_dense_connections:
            dense_feat = self.dense_conv(identity)
            dense_feat = self.dense_bn(dense_feat)
            out = out + dense_feat

        out = self.relu2(out)
        out = self.dropout2(out)

        # Attention
        if self.use_attention:
            out = self.attention(out)

        return out


# Lightweight version for faster training/inference
class ImprovedMultiPrimitiveUnetLight(nn.Module):
    """Lightweight version of ImprovedMultiPrimitiveUnet."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 2,
        base_channels: int = 32,
        depth: int = 3,
        dropout_rate: float = 0.1
    ):
        super().__init__()

        # Simplified architecture with fewer features
        self.encoder = nn.ModuleList()
        current_channels = in_channels

        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            self.encoder.append(
                self._make_conv_block(current_channels, out_ch)
            )
            current_channels = out_ch

        # Simple bottleneck with ASPP
        self.bottleneck = nn.Sequential(
            nn.Conv2d(current_channels, current_channels * 2, 3, padding=1),
            nn.BatchNorm2d(current_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(current_channels * 2, current_channels * 2, 3, padding=2, dilation=2),
            nn.BatchNorm2d(current_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate)
        )

        # Decoder
        self.decoder = nn.ModuleList()
        for i in range(depth):
            in_ch = current_channels * 2
            out_ch = current_channels // 2
            self.decoder.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
                    self._make_conv_block(out_ch * 2, out_ch)
                )
            )
            current_channels = out_ch

        # Final layer
        self.final = nn.Sequential(
            nn.Conv2d(current_channels, current_channels // 2, 3, padding=1),
            nn.BatchNorm2d(current_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate // 2),
            nn.Conv2d(current_channels // 2, out_channels, 1)
        )

    def _make_conv_block(self, in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        skip_connections = []
        current = x

        for encoder_block in self.encoder:
            current = encoder_block(current)
            skip_connections.append(current)
            current = F.max_pool2d(current, 2)

        # Bottleneck
        current = self.bottleneck(current)

        # Decoder
        for i, decoder_block in enumerate(self.decoder):
            skip = skip_connections[-(i + 1)]
            current = decoder_block[0](current)  # Upsample

            # Resize if needed
            if current.shape[-2:] != skip.shape[-2:]:
                current = F.interpolate(
                    current,
                    size=skip.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )

            current = torch.cat([current, skip], dim=1)
            current = decoder_block[1](current)  # Conv block

        # Final output
        output = self.final(current)

        # Ensure output size matches input
        if output.shape[-2:] != x.shape[-2:]:
            output = F.interpolate(
                output,
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

        return output