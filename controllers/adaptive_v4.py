"""Causal adaptive feedback. Measured temperature, command and noisy forecast only."""
import numpy as np
from controllers.feedback_v4 import forecasts


class Identifier:
    """RLS on normalized envelope and delivered-power terms."""
    def __init__(self, b):
        self.estimate = b.measured.copy()
        z = np.zeros_like(self.estimate)
        self.response,self.envelope = z+1.,z+.73
        self.aa,self.ab,self.bb = z+8.,z.copy(),z+8.
        self.noise = z.copy()
        self.x1,self.x2 = z.copy(),z.copy()
        self.seen = b.valid

    def observe(self,b,ambient,load,adapt):
        z = b.measured
        x,y = self.x1,self.x2
        if b.i:
            x = (b.u*np.where(b.u>=0,5500.,6200.)+self.prev_load)/6000.
        pred_change = self.response*x+self.envelope*y
        innovation = z-self.estimate-pred_change
        valid = b.valid & self.seen & (b.i>0)
        # A bounded error EWMA lowers measurement gain in persistent noise.
        self.noise = .8*self.noise+.2*np.where(valid,np.minimum(abs(innovation),1.),0.)
        gain = np.clip(1.-1.55*self.noise,.10,.98)
        if adapt:
            u,v = self.aa*x+self.ab*y,self.ab*x+self.bb*y
            divisor = .994+x*u+y*v
            accept = valid & (self.noise<.25) & (abs(innovation)<1.2)
            a,c = np.where(accept,u/divisor,0.),np.where(accept,v/divisor,0.)
            self.response = np.clip(self.response+a*innovation,.24,3.5)
            self.envelope = np.clip(self.envelope+c*innovation,.12,3.5)
            self.aa = np.where(accept,(self.aa-a*u)/.994,self.aa)
            self.ab = np.where(accept,(self.ab-a*v)/.994,self.ab)
            self.bb = np.where(accept,(self.bb-c*v)/.994,self.bb)
        self.estimate = self.estimate+pred_change+np.where(b.valid,gain*innovation,0.)
        self.seen = b.valid
        self.x2 = (ambient-self.estimate)/20.
        return self.estimate

    def record(self,command,load):
        self.prev_load = load
        self.x1 = (command*np.where(command>0,5500.,6200.)+load)/6000.


def adaptive(ctl,b):
    if not hasattr(ctl,"identifier"):
        ctl.identifier = Identifier(b)
    obs = ctl.identifier
    a,l,q,lead,ratio = forecasts(b,ctl.horizon)
    margin,kp,ff,charge,rate,blend,alpha,adapt = ctl.w.T
    pid = ctl.pid_step(b)
    temp = obs.observe(b,a,l,ctl.name!="history")
    feedback = np.clip(kp/np.maximum(.9,obs.response),.20,.89)
    drift = obs.envelope*(a-temp)/20.+obs.response*l/6000.
    edge = np.clip(1.8-margin-1.45*obs.noise,.3,1.5)
    # Center the target when the current disturbance exceeds capacity.
    sign = np.sign(drift)
    pre = np.where(ratio>1.2,np.maximum(0.,np.minimum(2.*edge,abs(q)*.002)-(lead-1)*.4),0.)
    aim = 22.+sign*edge-np.sign(q)*charge*pre
    if ctl.name=="history":
        aim = 22.+sign*edge
        cmd = pid + .28*(aim-22.)-.06*(temp-ctl.previous)
    else:
        # Coast until the predicted free response reaches the chosen boundary.
        free = temp+drift
        deadband = np.clip(free,np.minimum(22.,aim),np.maximum(22.,aim))
        desired = np.where((free-22)*sign>0,deadband, np.clip(free,22-edge,22+edge))
        raw = feedback*(desired-temp)-ff*drift/np.maximum(.5,obs.response)
        cmd = np.where(abs(free-22)<edge,0.,raw)
        cmd = np.where(pre>0,feedback*(aim-temp)-ff*drift/np.maximum(.5,obs.response),cmd)
        cmd = np.where(abs(temp-22)>1.85,feedback*(22.-temp)-drift/obs.response,cmd)
        if ctl.name in ("hybrid","curriculum","handover","dual","conservative","shield"):
            mix = np.clip(blend-.15,.35,.9)
            cmd = mix*cmd+(1.-mix)*pid
    ctl.previous = temp
    requested = np.clip(cmd,b.u-rate,b.u+rate).clip(-1,1)
    if ctl.name=="handover":
        requested = np.where((abs(temp-22)>1.65)|~b.valid,pid,requested)
    if ctl.name=="shield":
        passive = temp+(220.*(a-temp)+l)*.000164
        low,high = (20.5-passive)/.000164,(23.5-passive)/.000164
        bound = lambda x:x/np.where(x>=0.,5500.,6200.)
        requested = np.clip(requested,bound(low),bound(high)).clip(-1.,1.)
    obs.record(requested,l)
    return requested


def dispatch(ctl,b):
    """Learn a setpoint trajectory above a PI loop using observable disturbances."""
    from controllers.feedback_v4 import pid_step
    a,l,q,lead,ratio = forecasts(b,ctl.horizon)
    margin,kp,ff,charge,rate,blend,alpha,adapt = ctl.w.T
    if not hasattr(ctl,"offset"):
        ctl.offset = np.zeros_like(b.u)
        ctl.noise = np.zeros_like(b.u)
        ctl.old_load = l
    predicted = (b.u*6000+220*(a-ctl.previous)+ctl.old_load)/6000
    residual = b.measured-ctl.previous-predicted
    ctl.noise = .8*ctl.noise+.2*np.minimum(1.,abs(residual))
    ctl.filtered += np.clip(1.-1.7*ctl.noise,.13,1.)*(b.measured-ctl.filtered)
    ctl.previous,ctl.old_load = b.measured,l
    direction = np.tanh((220*(a-22.)+l)/950.)
    if ctl.name in ("reserve","buffer"):
        # Anticipate large heat gains before saturation. Retain the nominal PI loop
        # during difficult sustained conditions, reducing the learned offset.
        risk = np.clip(abs(q)/3800.,0.,1.)
        offset = (1.4-margin)*(1-risk**2)*direction
        if ctl.name=="buffer":
            offset *= .35
        offset -= np.where(ratio>1.2,charge*np.sign(q)*np.maximum(0.,1.7-.2*lead),0.)
        if not hasattr(ctl,"look"):
            # Use only issued noisy leads from the shared forecast cache below.
            ctl.look = b.bank.future_load
        peak = ctl.look[b.i,b.ids]
        offset = np.where((peak>3600.)&(l<3300.),-1.5,offset)
        offset = np.where((abs(b.u)>.82)|(ctl.noise>.24)|~b.valid,0.,offset)
        ctl.offset += np.clip(offset-ctl.offset,-.25,.25)
        u = pid_step(ctl,ctl.filtered,b.valid,b.u,(.45,.6),22.+np.clip(ctl.offset,-1.5,1.))
        return np.where((b.measured<19.7)&b.valid,1.,np.where((b.measured>24.3)&b.valid,-1.,u))
    reserve = np.clip(1.38-margin,.35,1.2)
    if ctl.name=="tracking":
        reserve *= .53
    offset = reserve*direction
    offset -= np.where(ratio>1.2,charge*np.sign(q)*np.maximum(0.,1.85-.19*lead),0.)
    alert = (q>4200.)|(l>3600.)
    # Stock cold before a load surge, then recover instead of following the high load upward.
    offset = np.where(alert,-1.35,offset)
    offset = np.where((ctl.noise>.28)|~b.valid,0.,offset)
    ctl.offset += np.clip(offset-ctl.offset,-rate,rate)
    target = 22.+np.clip(ctl.offset,-1.4,1.25)
    p = np.clip(.46*kp,.31,.55)
    u = pid_step(ctl,ctl.filtered,b.valid,b.u,(p,.72*ff),target)
    return np.where((b.measured<19.9)&b.valid,1.,np.where((b.measured>24.1)&b.valid,-1.,u))
