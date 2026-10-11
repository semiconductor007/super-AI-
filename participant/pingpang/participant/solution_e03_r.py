"""Explicit E03-R entry; same original detector lifecycle as E03-S."""
import json
from .solution_e03 import ROOT, Solution as ShortSolution
from .e03_events import EventConfig


class Solution(ShortSolution):
    def __init__(self):
        self.event_config = EventConfig(**json.loads((ROOT/'configs/e03_r.json').read_text(encoding='utf8')))
