"""Observation-only native-time candidate features; no runtime model side effects."""
from .features import (
    FEATURE_DIM,
    FEATURE_NAMES,
    PER_SLOT_CHANNELS,
    TARGET_OFFSETS_SECONDS,
    extract_candidate,
)

__all__ = ['FEATURE_DIM', 'FEATURE_NAMES', 'PER_SLOT_CHANNELS',
           'TARGET_OFFSETS_SECONDS', 'extract_candidate']
