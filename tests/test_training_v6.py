import numpy as np
import torch

from environment.batch_v4 import Bank
from environment.scenarios import generate
from pure_v6.training import Recipe, Replay, Trainer, gae


def test_gae_bootstraps_truncation_without_cross_episode_leakage():
    tensor=lambda x:torch.tensor(x,dtype=torch.float32)
    r=tensor([[1,1],[10,10]])
    v=tensor([[0,0],[0,0]])
    future=tensor([[5,5],[0,0]])
    terminal=torch.tensor([[False,True],[True,True]])
    done=torch.ones_like(terminal)
    result=gae(r,v,future,terminal,done,done)
    torch.testing.assert_close(result,tensor([[5.95,1.],[10,10]]))


def test_replay_wrap_and_restore():
    rb=Replay(2,capacity=3)
    rb.add(np.asarray([[0,0],[1,1]],dtype=np.float32))
    rb.add(np.asarray([[2,2],[3,3]],dtype=np.float32))
    clone=Replay(2,capacity=3)
    clone.restore(rb.state())
    np.testing.assert_equal(rb.sample(np.random.default_rng(2),20),clone.sample(np.random.default_rng(2),20))
    assert set(clone.sample(np.random.default_rng(2),100)[:,0])=={1,2,3}


def test_same_seed_resume_matches_weights(tmp_path):
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        r=Recipe("goal",forecast=0,width=16,lanes=8,steps=12)
        bank=Bank([generate(100+i) for i in range(320)])
        first=Trainer(r,7)
        path=tmp_path/"state.pt"
        first.train(bank,path)
        data_a,_=first.collect(bank)
        first.ppo(data_a)
        resumed=Trainer(r,7)
        resumed.restore(path)
        data_b,_=resumed.collect(bank)
        resumed.ppo(data_b)
        for a,b in zip(first.actor.parameters(),resumed.actor.parameters(),strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    finally:
        torch.set_num_threads(old)
