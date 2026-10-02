"""Fixed small A1 temporal head. Random initialization is not a trained solution."""
import torch
from torch import nn

from .features import FEATURE_NAMES

ARCHITECTURE = dict(version=1, features=list(FEATURE_NAMES), window=13,
                    sample_period_seconds=.04, width=32, dilations=[1,2,3],
                    classes=['background','bounce','racket'])


class TemporalEventHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Conv1d(len(FEATURE_NAMES),32,1)
        self.layers=nn.ModuleList(nn.Conv1d(32,32,3,padding=d,dilation=d) for d in [1,2,3])
        self.norms=nn.ModuleList(nn.LayerNorm(32) for _ in self.layers)
        self.activation=nn.GELU()
        self.output=nn.Linear(32,3)

    def forward(self,windows):
        if windows.ndim!=3 or windows.shape[1:]!=(13,len(FEATURE_NAMES)):
            raise ValueError('Expected [batch,13,16] original-frame time windows')
        x=self.activation(self.project(windows.transpose(1,2)))
        for layer,norm in zip(self.layers,self.norms):
            z=layer(x).transpose(1,2)
            x=x+self.activation(norm(z)).transpose(1,2)
        return self.output(x[:,:,6])


def load_trained_head(path,device='cpu'):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    if checkpoint.get('architecture')!=ARCHITECTURE:
        raise ValueError('Checkpoint architecture does not match the fixed A1 contract')
    provenance=checkpoint.get('provenance',{})
    if provenance.get('status')!='event_labels_reviewed_training_complete':
        raise ValueError('Unreviewed or synthetic training cannot be deployed')
    for key in ('label_sha256','split_sha256','source_inventory_sha256'):
        if not isinstance(provenance.get(key),str) or len(provenance[key])!=64:
            raise ValueError('Missing checkpoint provenance: '+key)
    model=TemporalEventHead();model.load_state_dict(checkpoint['state_dict'],strict=True)
    return model.to(device).eval(),provenance
