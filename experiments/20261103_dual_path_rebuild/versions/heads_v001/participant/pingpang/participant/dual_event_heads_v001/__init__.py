"""Reusable head structures only; no weights, feature extraction or fit policy."""

from .models import CONTACT_CLASSES, THREE_CLASSES, TemporalContactHead, ThreeClassMLP
from .losses import prepare_interval_targets, interval_nll

__all__ = ["CONTACT_CLASSES", "THREE_CLASSES", "TemporalContactHead",
           "ThreeClassMLP", "prepare_interval_targets", "interval_nll"]
