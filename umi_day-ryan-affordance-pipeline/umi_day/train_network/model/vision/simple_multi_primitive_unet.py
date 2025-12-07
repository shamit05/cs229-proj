"""
Simple U-Net for multi-primitive affordance prediction testing.
Compatible with train_multi_primitive_affordance.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleMultiPrimitiveUnet(nn.Module):
    """
    Simple U-Net for multi-primitive affordance prediction.

    Input: concatenated current view RGB + goal view RGB [6, H, W]
    Output: multi-channel affordance maps [num_primitives, H, W]

    This is a simplified version for testing purposes, based on the SimpleUnet
    from train_affordance.py but adapted for multi-primitive inputs/outputs.
    """

    def __init__(self, in_channels=6, out_channels=2):
        super().__init__()

        # Encoder (downsampling) - with residual connections
        self.enc1 = self._conv_block(in_channels, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)

        # Bottleneck with dilated convolutions
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, 512, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm2d(512),
            nn.GELU(),
        )

        # Decoder (upsampling) with proper skip connections
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self._decoder_block(512, 256)  # 512 from skip + 256 from up

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self._decoder_block(256, 128)  # 256 from skip + 128 from up

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self._decoder_block(128, 64)   # 128 from skip + 64 from up

        # Final layer - multi-channel output for primitives
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(16, out_channels, kernel_size=1)  # Multi-channel output
        )

        # Initialize weights properly
        self._initialize_weights()

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.MaxPool2d(2)
        )

    def _decoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def _initialize_weights(self):
        """Initialize weights to prevent training issues."""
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

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)  # 224x224 -> 112x112
        e2 = self.enc2(e1)  # 112x112 -> 56x56
        e3 = self.enc3(e2)  # 56x56 -> 28x28
        e4 = self.enc4(e3)  # 28x28 -> 14x14

        # Bottleneck with dilated convolutions
        b = self.bottleneck(e4)  # 14x14

        # Decoder with proper skip connections
        d3 = self.up3(b)  # 14x14 -> 28x28
        d3 = torch.cat([d3, e3], dim=1)  # Skip connection
        d3 = self.dec3(d3)

        d2 = self.up2(d3)  # 28x28 -> 56x56
        d2 = torch.cat([d2, e2], dim=1)  # Skip connection
        d2 = self.dec2(d2)

        d1 = self.up1(d2)  # 56x56 -> 112x112
        d1 = torch.cat([d1, e1], dim=1)  # Skip connection
        d1 = self.dec1(d1)

        # Upsample to original size
        d1 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False)  # 112x112 -> 224x224
        out = self.final_conv(d1)

        return out


class SimpleMultiPrimitiveUnetLight(nn.Module):
    """
    Lightweight version of SimpleMultiPrimitiveUnet for faster training.
    Based on MultiPrimitiveUnetLight but simplified for testing.
    """

    def __init__(self, in_channels=6, out_channels=2, base_channels=32, depth=3):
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