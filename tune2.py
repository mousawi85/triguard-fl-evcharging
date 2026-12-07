import time, numpy as np, lib
C = lib.load_clients()
t=time.time(); m,h = lib.federated(C, rounds=40, local_epochs=2, lr=3e-3, seed=0, bs=256); tt=time.time()-t
g={n: lib.metrics(m,c,split="va")["nmae"] for n,c in C.items()}
f={n: lib.metrics(lib.finetune(m,c),c,split="va")["nmae"] for n,c in C.items()}
print("bs256 r40e2 time",round(tt), "global",round(np.mean(list(g.values())),4),"ft",round(np.mean(list(f.values())),4), {n:round(v,4) for n,v in f.items()}, flush=True)
t=time.time(); lib.federated(C, rounds=1, local_epochs=2, seed=0, bs=256, dp=dict(eps=4.0,clip=1.0,batch=256), adv=dict(eps=0.1,steps=3,ratio=0.5), select=False); print("dp+at3 round bs256", round(time.time()-t), flush=True)
t=time.time(); lib.federated(C, rounds=1, local_epochs=2, seed=0, bs=256, dp=dict(eps=4.0,clip=1.0,batch=256), select=False); print("dp round bs256", round(time.time()-t), flush=True)
