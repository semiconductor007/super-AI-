"""Keep the original ZModel loader and predict; replace only its model forward.

The full checkpoint is still loaded strictly and put in eval by ZModel.  The
frozen source computes pos before the unused rotation branch.  Unknown source,
weight identity, structure, or training state selects the saved full forward.
"""
import hashlib
import types
from pathlib import Path

CHECKPOINT_SHA256 = 'fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77'
SOURCE_SHA256 = 'da83fb2462924168bed4fb6bf98c26507cae8638d7cccac0c5fccb1cb53e3eba'


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def position_forward(self, ball_pos, table_pos, mask, times):
    """Exact frozen MultiStageModel.forward prefix, through firststage.

    None occupies the unconsumed rotation return slot.  Do not simplify the
    original mask checks/conversion or substitute firststage's internal calls.
    """
    import torch
    B, T, _ = ball_pos.shape
    D = self.dim

    if mask.min() == 0 and mask.max() == 1:
        mask = torch.where(mask == 0, torch.tensor(float('-inf'), device=mask.device), torch.tensor(0.0, device=mask.device))
    elif mask.max() == 0 and mask.min() < -1e8:
        mask = mask
    else:
        raise ValueError('wrong format for masks. Should be 0, 1 or -1e9, 0.')

    pos, pos_token = self.firststage(ball_pos, table_pos, mask, times)
    return None, pos


def _eligible(z, original):
    model = z.model
    cls = type(model)
    if cls.__name__ != 'MultiStageModel' or cls.__module__ != 'participant_frozen_uplifting':
        return False, 'unknown_model_type'
    if getattr(original, '__func__', None) is not cls.forward:
        return False, 'modified_forward'
    code = getattr(original.__func__, '__code__', None)
    if code is None:
        return False, 'unknown_forward_source'
    try:
        if _digest(code.co_filename) != SOURCE_SHA256:
            return False, 'unknown_model_source'
        weight = Path(__file__).resolve().parents[1] / 'weights/z_auto/uplifting_ours.pt'
        if _digest(weight) != CHECKPOINT_SHA256:
            return False, 'unknown_checkpoint'
    except OSError:
        return False, 'identity_unavailable'
    expected = dict(dim=128, depth_firststage=12, depth_secondstage=4,
                    num_heads=4, mlp_dim=512, mode='dynamic',
                    time_rotation='new', use_skipconnection=True, full_backprop=False)
    if any(getattr(model, k, None) != v for k, v in expected.items()):
        return False, 'unknown_model_configuration'
    firststage = getattr(model, 'firststage', None)
    secondstage = getattr(model, 'secondstage', None)
    if (firststage is None or secondstage is None or
            not hasattr(secondstage, '__len__') or len(secondstage) != 4 or
            getattr(firststage, 'dim', None) != 128):
        return False, 'unknown_stage_structure'
    if any(module.training for module in model.modules()):
        return False, 'training_state'
    return True, 'frozen_connectstage_large_dynamic_new'


def install_position_forward(z):
    """Install once, returning small prepare metadata; no predict replacement."""
    if getattr(z, '_position_adapter', None) is not None:
        return z._position_adapter
    original = z.model.forward
    enabled, reason = _eligible(z, original)
    info = dict(enabled=enabled, reason=reason, checkpoint_sha256=CHECKPOINT_SHA256,
                model_source_sha256=SOURCE_SHA256, full_checkpoint_loaded=True,
                original_predict_preserved=True, unused_rotation_return=None)
    z._position_original_forward = original
    z._position_adapter = info
    if not enabled:
        return info

    def guarded(model, ball_pos, table_pos, mask, times):
        # If a caller later enables training or replaces firststage, use the
        # complete original forward. Runtime failures are not swallowed.
        if (any(module.training for module in model.modules()) or
                model.firststage is not firststage):
            return original(ball_pos, table_pos, mask, times)
        return position_forward(model, ball_pos, table_pos, mask, times)

    firststage = z.model.firststage
    z.model.forward = types.MethodType(guarded, z.model)
    return info
