"""
Multi-primitive U-Net architecture for affordance prediction.
Handles concatenated current+goal RGB inputs and multi-channel affordance outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class MultiPrimitiveUnet(nn.Module):
    """
    U-Net for multi-primitive affordance prediction.
    
    Input: concatenated current view RGB + goal view RGB [6, H, W]
    Output: multi-channel affordance maps [num_primitives, H, W]
    """
    
    def __init__(
        self,
        in_channels: int = 6,  # 3 (current RGB) + 3 (goal RGB)
        out_channels: int = 2,  # Number of primitives (pick, place, etc.)
        base_channels: int = 64,
        depth: int = 4,
        dropout_rate: float = 0.1,
        use_attention: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth
        self.use_attention = use_attention
        
        # Encoder (downsampling path)
        self.encoder_blocks = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()
        
        # First encoder block
        self.encoder_blocks.append(self._make_encoder_block(in_channels, base_channels))
        
        # Subsequent encoder blocks
        current_channels = base_channels
        for i in range(depth):
            out_channels = min(current_channels * 2, 512)
            self.downsample_blocks.append(
                nn.Conv2d(current_channels, out_channels, 3, stride=2, padding=1)
            )
            self.encoder_blocks.append(
                self._make_encoder_block(out_channels, out_channels)
            )
            current_channels = out_channels
        
        # Bottleneck
        bottleneck_channels = min(current_channels * 2, 512)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(current_channels, bottleneck_channels, 3, padding=1),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(bottleneck_channels, bottleneck_channels, 3, padding=1),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate)
        )
        
        # Decoder (upsampling path)
        self.decoder_blocks = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()
        
        # Decoder blocks
        decoder_channels = [bottleneck_channels]
        current_channels = bottleneck_channels
        
        for i in range(depth, -1, -1):
            skip_channels = base_channels * (2 ** min(i, depth - 1))
            if i == 0:
                skip_channels = base_channels
            
            upsample_channels = max(current_channels // 2, base_channels)
            
            self.upsample_blocks.append(
                nn.ConvTranspose2d(
                    current_channels,
                    upsample_channels,
                    kernel_size=2,
                    stride=2
                )
            )
            
            decoder_block = self._make_decoder_block(
                upsample_channels + skip_channels,
                upsample_channels
            )
            self.decoder_blocks.append(decoder_block)
            
            current_channels = upsample_channels
            decoder_channels.append(current_channels)
        
        # Attention mechanisms (optional)
        if use_attention:
            self.attention_blocks = nn.ModuleList()

            # Calculate gate and skip channels for each level
            # We need to match the order in which they'll be accessed during forward pass
            gate_channels_list = []
            skip_channels_list = []

            gate_channels = bottleneck_channels  # Start with bottleneck channels

            for i in range(depth, -1, -1):
                skip_channels = base_channels * (2 ** min(i, depth - 1))
                if i == 0:
                    skip_channels = base_channels

                # Calculate upsample channels for this level (same as decoder calculation)
                upsample_channels = max(gate_channels // 2, base_channels)

                skip_channels_list.append(skip_channels)
                gate_channels_list.append(upsample_channels)

                # Update gate channels for next iteration
                gate_channels = upsample_channels

            # Create attention blocks in reverse order to match forward pass access
            for gate_ch, skip_ch in zip(reversed(gate_channels_list), reversed(skip_channels_list)):
                self.attention_blocks.append(AttentionBlock(gate_ch, skip_ch))
        
        # Final output layers
        self.final_conv = nn.Sequential(
            nn.Conv2d(current_channels, current_channels // 2, 3, padding=1),
            nn.BatchNorm2d(current_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(current_channels // 2, out_channels, 1)
        )
        
        self._initialize_weights()
    
    def _make_encoder_block(self, in_ch: int, out_ch: int) -> nn.Sequential:
        """Create an encoder block with two conv layers."""
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def _make_decoder_block(self, in_ch: int, out_ch: int) -> nn.Sequential:
        """Create a decoder block with two conv layers."""
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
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
        Forward pass.
        
        Args:
            x: Input tensor [B, 6, H, W] - concatenated current+goal RGB
            
        Returns:
            Output tensor [B, num_primitives, H, W] - multi-channel affordance maps
        """
        # Encoder path
        encoder_outputs = []
        current = x
        
        for i, encoder_block in enumerate(self.encoder_blocks):
            current = encoder_block(current)
            encoder_outputs.append(current)
            
            if i < len(self.downsample_blocks):
                current = self.downsample_blocks[i](current)
        
        # Bottleneck
        bottleneck = self.bottleneck(current)
        
        # Decoder path
        current = bottleneck
        
        for i, (upsample_block, decoder_block) in enumerate(zip(self.upsample_blocks, self.decoder_blocks)):
            # Upsample
            current = upsample_block(current)
            
            # Get skip connection
            skip_idx = len(encoder_outputs) - 1 - i
            skip_connection = encoder_outputs[skip_idx]
            
            # Apply attention if enabled
            if self.use_attention and skip_idx < len(self.attention_blocks):
                skip_connection = self.attention_blocks[skip_idx](skip_connection, current)
            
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
        
        # Final output layer
        output = self.final_conv(current)
        
        # Ensure output size matches input size
        if output.shape[-2:] != x.shape[-2:]:
            output = F.interpolate(
                output,
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        return output


class AttentionBlock(nn.Module):
    """Attention mechanism for skip connections."""
    
    def __init__(self, gate_channels: int, skip_channels: int):
        super().__init__()
        
        self.gate_conv = nn.Conv2d(gate_channels, skip_channels, 1)
        self.skip_conv = nn.Conv2d(skip_channels, skip_channels, 1)
        self.attention_conv = nn.Conv2d(skip_channels, 1, 1)
        
    def forward(self, skip_connection: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """
        Apply attention to skip connection.
        
        Args:
            skip_connection: Skip connection tensor
            gate: Gate tensor (usually from decoder)
            
        Returns:
            Attended skip connection
        """
        # Ensure gate and skip have same spatial dimensions
        if gate.shape[-2:] != skip_connection.shape[-2:]:
            gate = F.interpolate(gate, size=skip_connection.shape[-2:], mode='bilinear', align_corners=False)
        
        # Transform gate and skip
        gate_transformed = self.gate_conv(gate)
        skip_transformed = self.skip_conv(skip_connection)
        
        # Compute attention weights
        attention = torch.sigmoid(self.attention_conv(torch.tanh(gate_transformed + skip_transformed)))
        
        # Apply attention
        return skip_connection * attention


class MultiPrimitiveUnetLight(nn.Module):
    """
    Lightweight version of MultiPrimitiveUnet for faster training/inference.
    """
    
    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 2,
        base_channels: int = 32,
        depth: int = 3
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Encoder
        self.encoder = nn.ModuleList()
        current_channels = in_channels
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            self.encoder.append(
                self._make_conv_block(current_channels, out_ch)
            )
            current_channels = out_ch
        
        # Bottleneck
        self.bottleneck = self._make_conv_block(
            current_channels,
            current_channels * 2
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
        self.final = nn.Conv2d(current_channels, out_channels, 1)
        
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