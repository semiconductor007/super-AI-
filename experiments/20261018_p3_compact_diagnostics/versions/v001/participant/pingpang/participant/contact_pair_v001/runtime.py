"""Inference only: no annotations, training adapters, GT, downloads or path search."""
import hashlib
import json
from pathlib import Path

import torch

from ..e06_v001.prior import Config, select
from .book import candidate_book
from .features import NAMES, make_features
from .models import create
from .selection import choose

ROOT = Path(__file__).resolve().parent


class Head:
    def __init__(self):
        self.config = json.loads((ROOT / 'config.json').read_text(encoding='utf8'))
        path = ROOT.parent / 'weights/contact_pair_v001/temporal_best.pth'
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.config['checkpoint_sha256']:
            raise ValueError('Frozen contact head checkpoint mismatch')
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if (ck['seed'], ck['epoch'], ck['protocol_sha256']) != (
                self.config['seed'], self.config['epoch'], self.config['training_protocol_sha256']):
            raise ValueError('Frozen contact head provenance mismatch')
        if ck['features'] != len(NAMES):
            raise ValueError('Contact feature schema mismatch')
        self.model = create('temporal', ck['features'])
        self.model.load_state_dict(ck['model_state_dict'], strict=True)
        self.model.eval()
        self.mean, self.std = ck['mean'], ck['std']

    def select_cached(self, book, x, spatial_keep, parents):
        """Same label-free selector for real runtime and fixed replay acceptance."""
        if len(x) == 0:
            if book or parents:
                raise ValueError('Events outside an empty feature timeline')
            return [], dict(changes=[],counts={},model_forwards=0)
        # Scope backend flags to this small CPU head. Parent GPU inference and
        # the process thread budget retain their existing settings.
        with torch.backends.mkldnn.flags(enabled=False), torch.inference_mode():
            scores = torch.softmax(self.model((torch.from_numpy(x)-self.mean)/self.std), -1).numpy()
        rows = [dict(candidate=c, conditional_landing_score=float(scores[c['frame_id'], 1])) for c in book]
        original = {(p['frame_id'], p['x'], p['y']) for p in parents}
        recorded = {(c['frame_id'], c['x'], c['y']) for c in book if 'final' in c['stages']}
        if original != recorded or len(original) != len(parents):
            raise ValueError('Actual parent events differ from candidate ledger')
        context = [dict(observed=bool(f[NAMES.index('observed')]),
                        turn_known=bool(f[NAMES.index('turn_known')])) for f in x]
        chosen, decisions, counts = choose(rows, context, len(x), self.config['selection'], spatial_keep)
        final = [{k:r['candidate'][k] for k in ('frame_id','x','y')} for r in chosen] if decisions else parents
        if len(final) != len(parents):
            raise AssertionError('Pair substitution changed the output count')
        return final, dict(changes=decisions, counts=counts, model_forwards=1,
                           conditional_class_scores_not_event_existence_probabilities=True)

    def apply(self, diagnostic, frames, width, height, fps, parents):
        book = candidate_book(diagnostic)
        x = make_features(diagnostic, frames, width=width, height=height, fps=fps)
        config = Config(**diagnostic['e06_config']) if diagnostic.get('e06_config') else Config()
        _, spatial = select(book, diagnostic['e06']['prior'], config)
        keep = {(r['event']['frame_id'], r['event']['x'], r['event']['y']):r['kept']
                for r in spatial['decisions']}
        return self.select_cached(book, x, keep, parents)
