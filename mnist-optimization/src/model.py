import torch.nn as nn

class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(1, 28, kernel_size=3),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(28 * 13 * 13, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.network(x)
