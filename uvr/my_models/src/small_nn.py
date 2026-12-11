"""A small convolutional network that predicts a *mask* on the mixture spectrogram.

Input / output: [batch, 4, DIM_F, DIM_T] (L-real, L-imag, R-real, R-imag),
the contract expected by UVR's MDX-Net engine.

Idea (time-frequency masking): the vocals are some of the energy of the mixture,
at certain (frequency, time) points. The network looks at the *magnitude* of the
mixture and outputs, for each point, a number between 0 and 1: "which fraction of
this point is vocals". The estimated vocals spectrogram is mixture * mask.
Keeping the mask in [0, 1] means the output can never be louder than the mixture,
which makes learning much easier than predicting the spectrogram from scratch.
"""

import torch
from torch import nn


class SmallMaskNet(nn.Module):
    def __init__(self, hidden: int = 16, dilations=(1, 2, 4, 8, 1)):
        super().__init__()
        layers, in_ch = [], 2  # 2 input features: |L| and |R|
        for d in dilations:
            # dilation d: the 3x3 kernel looks d pixels away, so the receptive
            # field grows fast (context in time and frequency) at low cost.
            layers += [
                nn.Conv2d(in_ch, hidden, kernel_size=3, padding=d, dilation=d),
                nn.BatchNorm2d(hidden),
                nn.ReLU(),
            ]
            in_ch = hidden
        layers += [nn.Conv2d(hidden, 2, kernel_size=1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, spectrogram: torch.Tensor):
        left = spectrogram[:, 0:2]  # (real, imag)
        right = spectrogram[:, 2:4]
        # magnitude of each complex number, log-compressed: audio magnitudes span
        # several orders of magnitude, the log puts them on a scale a net can use
        mag = torch.stack(
            [
                torch.sqrt(left.pow(2).sum(dim=1) + 1e-8),
                torch.sqrt(right.pow(2).sum(dim=1) + 1e-8),
            ],
            dim=1,
        )  # [B, 2, F, T]
        mask = self.net(torch.log1p(10 * mag))  # [B, 2, F, T], in [0, 1]
        # same mask on real and imaginary part: scales the magnitude, keeps the phase
        return torch.cat([left * mask[:, 0:1], right * mask[:, 1:2]], dim=1)
