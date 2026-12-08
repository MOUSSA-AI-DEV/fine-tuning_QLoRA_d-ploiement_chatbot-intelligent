import torch.nn as nn


class SimpleModel(nn.Module):
    """Minimal linear model y = w1*x1 + w2*x2 + b for pedagogical PyTorch loop (M3)."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, x):
        return self.linear(x)
