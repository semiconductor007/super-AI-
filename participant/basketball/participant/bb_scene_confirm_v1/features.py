"""Color-free low-resolution spatial layout derived from the same image features."""
import numpy as np

FEATURE_VERSION='gray_layout_normalized_grad_edges_v1_444'
def structure(features):
    features=np.asarray(features,np.float32).reshape(-1,478)
    thumb=features[:,:432].reshape(-1,9,16,3)
    luma=thumb@np.asarray([.299,.587,.114],np.float32)
    centered=luma-luma.mean(axis=(1,2),keepdims=True)
    z=np.clip(centered/(luma.std(axis=(1,2),keepdims=True)+.05),-4,4)
    dx=np.diff(z,axis=2,prepend=z[:,:,:1]); dy=np.diff(z,axis=1,prepend=z[:,:1,:])
    result=np.concatenate([z.reshape(-1,144),dx.reshape(-1,144),dy.reshape(-1,144),features[:,460:472]],axis=1).astype(np.float32)
    assert result.shape[1]==444 and np.isfinite(result).all()
    return result
