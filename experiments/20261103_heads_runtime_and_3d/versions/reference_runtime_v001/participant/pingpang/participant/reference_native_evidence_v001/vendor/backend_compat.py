"""Module-local SDPA bridge for empty query rows on fixed PyTorch2.1.2.

Ordinary attention rows are unchanged; padded query rows return zero.
Does not mutate torch.nn.functional or any checkpoint tensors.
"""
def install(module,torch):
 native=torch.nn.functional.scaled_dot_product_attention
 def safe(q,k,v,attn_mask=None,**kwargs):
  if attn_mask is None:return native(q,k,v,attn_mask=None,**kwargs)
  empty=(~attn_mask).all(dim=-1,keepdim=True) if attn_mask.dtype==torch.bool else torch.isneginf(attn_mask).all(dim=-1,keepdim=True)
  # Keep the test and repair on the device; Python bool would synchronize CUDA.
  fixed=torch.where(empty,torch.ones_like(attn_mask) if attn_mask.dtype==torch.bool else torch.zeros_like(attn_mask),attn_mask)
  output=native(q,k,v,attn_mask=fixed,**kwargs)
  return torch.where(empty,torch.zeros_like(output),output)
 class Functional:
  scaled_dot_product_attention=staticmethod(safe)
  def __getattr__(self,name):return getattr(torch.nn.functional,name)
 class NN:
  functional=Functional()
  def __getattr__(self,name):return getattr(torch.nn,name)
 module.nn=NN()
 return safe
