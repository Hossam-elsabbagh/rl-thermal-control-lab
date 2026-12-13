"""Interpretable feedback policies. Only explicitly named oracles may see equipment."""
import numpy as np




def pid_step(p, measured, valid, applied, gains=(.55,1.2), target=22.):
    e = target-measured
    kp,ki = gains
    candidate = p.integral + ki*e/12.
    output = kp*e + candidate
    freeze = ((abs(output)>1)&(output*e>0)) | ((p.last-applied)*e>.001)
    p.integral = np.where(valid&~freeze,candidate,p.integral)
    p.last = np.where(valid,np.clip(kp*e+p.integral,-1.,1.),p.last)
    return p.last


def potential(t, held):
    return -.25*np.maximum(abs(t-22.)-.2,0.) + .15*held/900.


def goal_reward(before, after, action, prev, unsafe, win, catastrophe, end):
    # Over 288 steps maximum accumulated nonterminal penalty < 14.4.
    # Use undiscounted episodic returns and zero terminal potential.
    base = -.01-.02*unsafe-.005*(abs(action)>=.999)-.005*abs(action-prev)
    return base+20.*win-25.*catastrophe+np.where(end,0.,after)-before


class Feedback:
    def __init__(self, sim, name, theta, gains=(.55,1.2), horizon=24):
        self.name, self.w, self.gains, self.horizon = name,theta,gains,horizon
        self.integral = np.zeros_like(sim.t)
        self.last = self.integral.copy()
        self.filtered = self.previous = sim.measured
        self.window = np.zeros((6,len(sim.t)))
        self.n = 0
        self.switches = 0

    def goal(self,b):
        # Legacy goal observations expose current weather and internal gains.
        e = 22.-b.measured
        self.filtered = .25*self.filtered+.75*b.measured
        self.window[b.i%6] = e
        delta = self.previous-b.measured
        self.previous = b.measured
        x = np.array([e/2,delta,self.window.mean(axis=0)/2,(288-b.i)/288+0*e,
                      b.u,b.measured-self.filtered,(b.measured-b.ambient)/20,b.load/6000])
        self.features = x
        kp,kd,ki,ff,slew,filter_gain,offset,time = self.w.T
        pid = pid_step(self,b.measured,b.valid,b.u,self.gains)
        balance = (220*(b.measured-b.ambient)-b.load)
        feed = balance/np.where(balance>=0,5500.,6200.)
        error = e+filter_gain*x[5]
        raw = kp*error+kd*delta+ki*x[2]+ff*feed+offset+time*x[3]
        if self.name == "residual":
            raw = pid + np.clip(raw-pid,-.35,.35)
        if self.name == "plain":
            return np.clip(kp*e+ff*feed,-1.,1.)
        return np.clip(raw,b.u-slew,b.u+slew).clip(-1.,1.)

    def act(self,b):
        if self.name in ("PID","Feed-forward PID"):
            u = pid_step(self,b.measured,b.valid,b.u,self.gains)
            if self.name=="PID":
                return u
            ambient, load, *_ = forecasts(b,self.horizon)
            q = 220*(b.measured-ambient)-load
            return (u+self.w[:,0]*q/np.where(q>=0,5500.,6200.)).clip(-1,1)
        if self.name=="Thermostat":
            e = 22-b.measured
            self.last = np.where(((self.last>0)&(e<=.15))|((self.last<0)&(e>=-.15)),0.,self.last)
            self.last = np.where(abs(e)>=.25,.8*np.sign(e),self.last)
            return self.last
        if b.task=="goal":
            return self.goal(b)
        return self.economic(b)
