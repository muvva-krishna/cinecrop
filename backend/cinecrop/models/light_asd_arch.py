"""Light-ASD (CVPR 2023) PyTorch architecture matching pretrain_AVA_CVPR.model state_dict."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Audio_Block(nn.Module):
    """Dual-branch 2D conv block (3x1+1x3 and 5x1+1x5) for MFCC features."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.relu = nn.ReLU()

        self.m_3 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.bn_m_3 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)
        self.t_3 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.bn_t_3 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)

        self.m_5 = nn.Conv2d(in_channels, out_channels, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.bn_m_5 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)
        self.t_5 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 5), padding=(0, 2), bias=False)
        self.bn_t_5 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)

        self.last = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 1), padding=(0, 0), bias=False)
        self.bn_last = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_3 = self.relu(self.bn_m_3(self.m_3(x)))
        x_3 = self.relu(self.bn_t_3(self.t_3(x_3)))

        x_5 = self.relu(self.bn_m_5(self.m_5(x)))
        x_5 = self.relu(self.bn_t_5(self.t_5(x_5)))

        x = x_3 + x_5
        x = self.relu(self.bn_last(self.last(x)))
        return x


class Visual_Block(nn.Module):
    """Dual-branch 3D conv block (spatial + temporal factorized) for face crops."""

    def __init__(self, in_channels: int, out_channels: int, is_down: bool = False) -> None:
        super().__init__()
        self.relu = nn.ReLU()
        stride = (1, 2, 2) if is_down else (1, 1, 1)

        self.s_3 = nn.Conv3d(
            in_channels, out_channels, kernel_size=(1, 3, 3), stride=stride, padding=(0, 1, 1), bias=False
        )
        self.bn_s_3 = nn.BatchNorm3d(out_channels, momentum=0.01, eps=0.001)
        self.t_3 = nn.Conv3d(out_channels, out_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0), bias=False)
        self.bn_t_3 = nn.BatchNorm3d(out_channels, momentum=0.01, eps=0.001)

        self.s_5 = nn.Conv3d(
            in_channels, out_channels, kernel_size=(1, 5, 5), stride=stride, padding=(0, 2, 2), bias=False
        )
        self.bn_s_5 = nn.BatchNorm3d(out_channels, momentum=0.01, eps=0.001)
        self.t_5 = nn.Conv3d(out_channels, out_channels, kernel_size=(5, 1, 1), padding=(2, 0, 0), bias=False)
        self.bn_t_5 = nn.BatchNorm3d(out_channels, momentum=0.01, eps=0.001)

        self.last = nn.Conv3d(out_channels, out_channels, kernel_size=(1, 1, 1), padding=(0, 0, 0), bias=False)
        self.bn_last = nn.BatchNorm3d(out_channels, momentum=0.01, eps=0.001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_3 = self.relu(self.bn_s_3(self.s_3(x)))
        x_3 = self.relu(self.bn_t_3(self.t_3(x_3)))

        x_5 = self.relu(self.bn_s_5(self.s_5(x)))
        x_5 = self.relu(self.bn_t_5(self.t_5(x_5)))

        x = x_3 + x_5
        x = self.relu(self.bn_last(self.last(x)))
        return x


class visual_encoder(nn.Module):
    """3D CNN visual encoder producing (B, T, 128) embeddings from (B, 1, T, 112, 112)."""

    def __init__(self) -> None:
        super().__init__()
        self.block1 = Visual_Block(1, 32, is_down=True)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        self.block2 = Visual_Block(32, 64)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        self.block3 = Visual_Block(64, 128)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.pool2(x)

        x = self.block3(x)

        x = x.transpose(1, 2)
        B, T, C, W, H = x.shape
        x = x.reshape(B * T, C, W, H)
        # Global spatial max pool; torch.amax exports cleanly to ONNX ReduceMax
        x = torch.amax(x, dim=(-2, -1), keepdim=True)
        x = x.view(B, T, C)
        return x


class audio_encoder(nn.Module):
    """2D CNN audio encoder producing (B, T_a//4, 128) embeddings from (B, 1, 13, T_a)."""

    def __init__(self) -> None:
        super().__init__()
        self.block1 = Audio_Block(1, 32)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))

        self.block2 = Audio_Block(32, 64)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))

        self.block3 = Audio_Block(64, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = F.max_pool2d(x, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))

        x = self.block2(x)
        x = F.max_pool2d(x, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))

        x = self.block3(x)
        x = torch.mean(x, dim=2, keepdim=True)
        x = x.squeeze(2).transpose(1, 2)
        return x


class BGRU(nn.Module):
    """Bidirectional GRU implemented as explicit forward + backward GRUs (matching Light-ASD)."""

    def __init__(self, channel: int) -> None:
        super().__init__()
        self.gru_forward = nn.GRU(
            input_size=channel, hidden_size=channel, num_layers=1, bidirectional=False, bias=True, batch_first=True
        )
        self.gru_backward = nn.GRU(
            input_size=channel, hidden_size=channel, num_layers=1, bidirectional=False, bias=True, batch_first=True
        )
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gru_forward(x)
        x = self.gelu(x)
        x = torch.flip(x, dims=[1])
        x, _ = self.gru_backward(x)
        x = torch.flip(x, dims=[1])
        x = self.gelu(x)
        return x


class ASD_Model(nn.Module):
    """Core Light-ASD audio-visual encoder + BGRU fusion model."""

    def __init__(self) -> None:
        super().__init__()
        self.visualEncoder = visual_encoder()
        self.audioEncoder = audio_encoder()
        self.GRU = BGRU(128)

    def forward_visual_frontend(self, x: torch.Tensor) -> torch.Tensor:
        B, T, W, H = x.shape
        x = x.view(B, 1, T, W, H)
        x = (x / 255.0 - 0.4161) / 0.1688
        return self.visualEncoder(x)

    def forward_audio_frontend(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1).transpose(2, 3)
        return self.audioEncoder(x)

    def forward_audio_visual_backend(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x = x1 + x2
        x = self.GRU(x)
        return torch.reshape(x, (-1, 128))

    def forward_visual_backend(self, x: torch.Tensor) -> torch.Tensor:
        return torch.reshape(x, (-1, 128))

    def forward(self, audioFeature: torch.Tensor, visualFeature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        audioEmbed = self.forward_audio_frontend(audioFeature)
        visualEmbed = self.forward_visual_frontend(visualFeature)
        outsAV = self.forward_audio_visual_backend(audioEmbed, visualEmbed)
        outsV = self.forward_visual_backend(visualEmbed)
        return outsAV, outsV


class lossAV(nn.Module):
    """Audio-visual classification head matching Light-ASD checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.FC = nn.Linear(128, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.FC(x)
        return F.softmax(x, dim=-1)[:, 1]


class lossV(nn.Module):
    """Visual-only auxiliary classification head matching Light-ASD checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.FC = nn.Linear(128, 2)


class LightASDNet(nn.Module):
    """Complete Light-ASD network combining ASD_Model and lossAV head for ONNX export."""

    def __init__(self) -> None:
        super().__init__()
        self.model = ASD_Model()
        self.lossAV = lossAV()
        self.lossV = lossV()

    def forward(self, audio_feature: torch.Tensor, visual_feature: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio_feature: (B, T_a, 13) float32 MFCCs at 100 Hz (T_a = 4 * T_v).
            visual_feature: (B, T_v, 112, 112) float32 grayscale face crops in [0, 255].

        Returns:
            probs: (B, T_v) float32 active-speaker probabilities in [0, 1].
        """
        B, T_v, _, _ = visual_feature.shape
        outs_av, _ = self.model(audio_feature, visual_feature)
        probs = self.lossAV(outs_av)
        return probs.view(B, T_v)
