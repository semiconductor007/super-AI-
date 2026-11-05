"""A zero-initialized residual preserves the original union before fitting."""
from torch import nn

CLASSES = ("table_contact", "racket_hit", "background")


class ResidualFusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(26, 16), nn.ReLU(), nn.Linear(16, 3))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        return self.network(features)
