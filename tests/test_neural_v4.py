import numpy as np
import torch
from environment.plant import Plant
from scripts.v4_neural import physics, Actor
from scripts.v4_kaggle import FILES,LAUNCH,PREPARE


def test_gradient_and_gru_shapes():
    p = Plant()
    u = torch.tensor(.21,dtype=torch.float64,requires_grad=True)
    args = [torch.tensor(float(v),dtype=torch.float64) for v in
            (22.,12.,100.,p.capacity,p.conductance,p.heat_w,p.cool_w)]
    t,_ = physics(args[0],u,*args[1:])
    t.backward()
    x = 22.
    for _ in range(6):
        x = p.advance(x,12.,.21*p.heat_w,100.,50.)
    assert abs(t.item()-x)<1e-12 and u.grad>0
    assert Actor(True)(torch.zeros(4,3,8))[0].shape==(4,3)


def test_development_only_gpu_bundle():
    assert all(not name.startswith(("data/","models/","results/")) for name in FILES)
    assert "final" not in PREPARE and "cuda:" in LAUNCH
    compile(PREPARE,"generator","exec")
    compile(LAUNCH,"gpu","exec")
