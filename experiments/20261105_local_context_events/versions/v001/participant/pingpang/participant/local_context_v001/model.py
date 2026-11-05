"""Keep the original local classifier and learn only a contextual residual."""
import torch
from torch import nn

from ..event_decision_v001.model import CLASSES, EventDecisionModel


class LocalContextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = EventDecisionModel()
        self.local.requires_grad_(False)
        self.local.eval()
        self.context_head = nn.Sequential(nn.Linear(288, 32), nn.ReLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.context_head[-1].weight)
        nn.init.zeros_(self.context_head[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.local.eval()
        return self

    @torch.no_grad()
    def encode(self, sequence, summary):
        if not len(sequence):
            return sequence.new_empty((0, 96))
        h = self.local.project(sequence.transpose(1, 2))
        for layer in self.local.layers:
            h = h + torch.nn.functional.silu(layer(h))
        hidden_summary = self.local.summary[1](self.local.summary[0](summary))
        return torch.cat((h[:, :, 7], hidden_summary), dim=1)

    @torch.no_grad()
    def local_logits(self, embeddings):
        return (self.local.temporal(embeddings[:, :32]) +
                self.local.summary[2](embeddings[:, 32:])) * 0.5

    def context_features(self, embeddings, member_rows, center_rows):
        """Pool each actual member set once; window identity is not a feature."""
        if len(member_rows) != len(center_rows):
            raise ValueError("Each candidate needs one center and reliable context")
        if not member_rows:
            return embeddings.new_empty((0, 288))
        unique, positions, mapping = [], {}, []
        for members, center in zip(member_rows, center_rows):
            key = tuple(sorted(set(members)))
            if not key or center not in key:
                raise ValueError("Reliable context must include its candidate center")
            if key not in positions:
                positions[key] = len(unique)
                unique.append(key)
            mapping.append(positions[key])
        width = max(len(rows) for rows in unique)
        indices = torch.tensor([list(rows) + [rows[0]] * (width - len(rows)) for rows in unique],
                               dtype=torch.long, device=embeddings.device)
        lengths = torch.tensor([len(rows) for rows in unique], dtype=torch.long, device=embeddings.device)
        valid = torch.arange(width, device=embeddings.device)[None, :] < lengths[:, None]
        values = embeddings[indices]
        mean = (values * valid[:, :, None]).sum(1) / lengths[:, None]
        maximum = values.masked_fill(~valid[:, :, None], -torch.inf).amax(1)
        mapping = torch.tensor(mapping, dtype=torch.long, device=embeddings.device)
        centers = torch.tensor(center_rows, dtype=torch.long, device=embeddings.device)
        return torch.cat((embeddings[centers], mean[mapping], maximum[mapping]), dim=1)

    def candidate_logits(self, embeddings, member_rows, center_rows):
        context = self.context_features(embeddings, member_rows, center_rows)
        return self.local_logits(context[:, :96]) + self.context_head(context)

    def forward(self, sequence, summary, member_rows, center_rows):
        return self.candidate_logits(self.encode(sequence, summary), member_rows, center_rows)
