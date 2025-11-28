import torch
import torch.nn as nn


class EinsteinSolidHead(nn.Module):
    def __init__(self, latent_dim: int, gh_order: int = 3):
        super().__init__()
        self.latent_dim = latent_dim
        self.gh_order = gh_order
        # TODO: tu później wstawisz GH / oscylator / Einstein solid

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: [B, latent_dim] - latenty z LeJEPA
        Na razie placeholder: energia = ||z||^2
        """
        energy = (z ** 2).sum(dim=-1)  # [B]
        return energy
