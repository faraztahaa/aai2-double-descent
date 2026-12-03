import torch.nn as nn


class WidthScaledMLP(nn.Module):
    """
    A 2-hidden-layer MLP whose hidden width `k` controls model capacity.
    Architecture: 784 -> k -> k -> 10
    """
    def __init__(self, width: int, input_dim: int = 784, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, num_classes),
        )

    def forward(self, x):
        return self.net(x)

    def count_parameters(self) -> int:
        """Returns the exact number of trainable parameters (p)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)