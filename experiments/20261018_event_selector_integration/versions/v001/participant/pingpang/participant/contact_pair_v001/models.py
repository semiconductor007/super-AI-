"""Two fixed conditional classifiers. Output classes: racket_hit, landing."""
import torch
from torch import nn

class Linear(nn.Module):
    def __init__(self,features):super().__init__();self.classifier=nn.Linear(features,2)
    def forward(self,x):return self.classifier(x)

class Temporal(nn.Module):
    def __init__(self,features,width=32):
        super().__init__();self.project=nn.Conv1d(features,width,1)
        self.layers=nn.ModuleList([nn.Conv1d(width,width,3,padding=d,dilation=d) for d in (1,2,4)])
        self.classifier=nn.Conv1d(width,2,1)
    def forward(self,x):
        h=self.project(x.T[None])
        for layer in self.layers:h=h+torch.nn.functional.silu(layer(h))
        return self.classifier(h)[0].T

def create(name,features):
    if name=='linear':return Linear(features)
    if name=='temporal':return Temporal(features)
    raise ValueError(name)
