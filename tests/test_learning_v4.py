import numpy as np
from controllers.feedback_v4 import Feedback,goal_reward,potential
from environment.batch_v4 import Batch,Bank
from environment.scenarios import generate


def test_nonterminal_reward_cannot_reward_delay_or_shutdown():
    steps = np.arange(1,289)
    # Potential telescopes and all running terms are nonpositive.
    waiting = goal_reward(0.,0.,0.,0.,False,False,False,False)
    win = goal_reward(0.,0.,0.,0.,False,True,False,True)
    worst = goal_reward(0.,0.,1.,-1.,True,False,False,False)
    crash = goal_reward(0.,0.,0.,0.,True,False,True,True)
    assert (np.diff((steps-1)*waiting+win)<0).all()
    assert 20+288*worst > 0 > 288*worst > crash
    assert potential(22.,900) > potential(22.,0) > potential(23.,0)


def test_goal_feedback_bounds_and_observation():
    b = Batch(Bank([generate(10017),generate(10018)]),"goal")
    w = np.array([[.8,.01,.01,1.,.5,.01,0.,0.]]*2)
    ctl = Feedback(b,"feedback",w)
    for _ in range(3):
        cmd = ctl.act(b)
        assert np.isfinite(ctl.features).all() and ctl.features.shape == (8,2)
        assert (abs(cmd-b.u)<=.50000001).all()
        b.step(cmd)


def test_deterministic_rollout_stops_and_conserves():
    from scripts.v4_train import rollout,initial
    bank = Bank([generate(23001),generate(23002)])
    p,_ = initial("feedback")
    r = rollout(bank,"goal","feedback",np.stack([p,p]))
    assert r["success"].all()
    np.testing.assert_array_equal(r["returns"],rollout(bank,"goal","feedback",p)["returns"])
