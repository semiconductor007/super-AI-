"""Small permutation-invariant person relation encoder with trajectory context."""
import torch
from torch import nn


class PoseEventModel(nn.Module):
    def __init__(self, use_pose=True, person_dimensions=57):
        super().__init__()
        self.use_pose = use_pose
        self.trajectory = nn.Sequential(nn.Linear(44, 16), nn.ReLU())
        self.person = nn.Sequential(nn.Linear(person_dimensions, 12), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(40, 16), nn.ReLU(), nn.Linear(16, 3))

    def forward(self, trajectory, persons, weights):
        context = self.trajectory(trajectory)
        if self.use_pose:
            encoded = self.person(persons) * weights[:, :, None]
            mean = encoded.sum(dim=1)/(1+weights.sum(dim=1, keepdim=True))
            # The zero token represents no positive visual evidence; padding
            # and empty detections cannot win through the encoder's bias.
            null = encoded.new_zeros((len(encoded), 1, encoded.shape[-1]))
            maximum = torch.cat((encoded, null), dim=1).amax(dim=1)
            visual = torch.cat((mean, maximum), dim=1)
        else:
            visual = context.new_zeros((len(context), 24))
        return self.head(torch.cat((context, visual), dim=1))


def rejection_mask(probabilities, has_pose):
    """A fixed prototype gate, not a calibrated confidence guarantee."""
    return has_pose & (probabilities[:, 1] > .5)
