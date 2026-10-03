"""Check the interval/negative loss actually used in the CPU experiment."""
import numpy as np
from local_pilot import EXP,dump,loss_gradient

rng=np.random.default_rng(9);z=rng.normal(size=(12,3))
rows=[dict(x=np.zeros((12,1)),p=dict(events=[dict(a=2,b=4,k=1),dict(a=6,b=8,k=2)],negative_frames=[0,10]))]
def loss(z):
    lp=z-np.logaddexp.reduce(z,axis=1)[:,None]
    return loss_gradient(lp,rows)
v,g=loss(z);err=[]
for i in range(12):
    for j in range(3):
        a=z.copy();b=z.copy();a[i,j]+=1e-5;b[i,j]-=1e-5
        err.append(abs((loss(a)[0]-loss(b)[0])/2e-5-g[i,j]))
assert max(err)<1e-7
assert np.array_equal(g[[1,5,9,11]],np.zeros((4,3)))
a=z.copy();a[[1,5,9,11]]+=100;assert abs(loss(a)[0]-v)<1e-12
dump(EXP/'analysis/loss_verification.json',dict(finite_difference_points=36,max_gradient_error=max(err),unknown_gradient_zero=True,unknown_logits_no_effect=True,background_from_explicit_flights_only=True))
print('36 gradient checks and unknown-frame masking passed',max(err))
