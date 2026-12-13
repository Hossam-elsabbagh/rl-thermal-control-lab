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

    def pid_step(self,b):
        return pid_step(self,b.measured,b.valid,b.u,self.gains)

    def act(self,b):
        if self.name in ("dispatch","tracking","reserve","buffer"):
            from controllers.adaptive_v4 import dispatch
            return dispatch(self,b)
        if self.name in ("history","rls","hybrid","curriculum","dual","conservative","shield","handover"):
            from controllers.adaptive_v4 import adaptive
            return adaptive(self,b)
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

    def economic(self,b):
        """Balance disturbance rejection against storage before an expensive period."""
        ambient,load,expected,lead,price_ratio = forecasts(b,self.horizon)
        room = b.measured
        margin,kp,ff,charge,rate,blend,alpha,adapt = self.w.T
        if self.name=="guard_ppo":
            margin = np.maximum(.4,margin)
            rate = np.maximum(rate,.65)
        if self.name=="Oracle MPC":
            heat,cool,g,c = b.heat_w,b.cool_w,b.conductance,b.capacity
        else:
            heat,cool,g,c = 5500.,6200.,220.,1800000.
        # Forecast issued one step ago estimates current forcing, unlike lead zero truth.
        diff = room-self.previous
        self.filtered = np.where(b.valid,alpha*room+(1-alpha)*self.filtered,self.filtered)
        self.previous = room
        feedback = room
        r = (1-50*g/c)**6
        response = (1-r)/g
        passive = r*feedback+(1-r)*ambient+response*load
        need = g*(ambient-feedback)+load
        q = expected
        # Limit storage by the predicted thermal demand and available charging power.
        head = 2.-margin
        direction = np.sign(q)
        distance = np.minimum(2*head,np.maximum(0.,abs(q)-200.)*.0024)
        strength = np.where(price_ratio>1.2,charge,0.)
        pre = np.minimum(distance*strength,np.maximum(0.,distance-(lead-1)*.46))
        low = 22-head+np.where(direction<0,pre,0.)
        high = 22+head-np.where(direction>0,pre,0.)
        endpoint = np.clip(passive,low,high)
        thermal = (endpoint-passive)/response
        base = thermal/np.where(thermal>=0,heat,cool)
        if self.name in ("Nominal MPC","Oracle MPC"):
            # Receding-horizon shooting over immediate and store-energy plans.
            # Predicted passive drift uses the issued mean forcing. The terminal
            # value prices a shortfall against forecast energy needed at the peak.
            if price_ratio>1.2:
                choices = np.array([np.clip(passive,22-head,22+head),
                                    endpoint,np.clip(passive-direction*.8,22-head,22+head)])
                actions = (choices-passive)/response
                actions = np.clip(actions/np.where(actions>=0,heat,cool),
                                  np.maximum(-1,b.u-(b.ramp if self.name=="Oracle MPC" else .65)),
                                  np.minimum(1,b.u+(b.ramp if self.name=="Oracle MPC" else .65)))
                actual = actions*np.where(actions>=0,heat,cool)
                next_temp = passive+response*actual
                electric = np.where(actual>0,actual/(b.efficiency if self.name=="Oracle MPC" else .98),
                                    -actual/(b.cop if self.name=="Oracle MPC" else 3.2))
                stored = np.maximum(0.,head-direction*(next_temp-22))
                value = np.minimum(stored*r**(lead-1),distance)/response
                value /= np.where(direction>0,b.cop if self.name=="Oracle MPC" else 3.2,
                                  b.efficiency if self.name=="Oracle MPC" else .98)
                cost = electric-price_ratio*value+1e6*np.maximum(0.,abs(next_temp-22)-head)
                base = actions[np.argmin(cost,axis=0),np.arange(len(room))]
            return base.clip(-1.,1.)
        correction = (kp-1.)*(endpoint-passive)-(ff-1.)*need/6000.
        at_edge = (passive<low)|(passive>high)
        u = base+np.where(at_edge,correction,0.)
        if self.name=="guard_ppo":
            # Tighten near the operating limits with a one-step nominal projection.
            u = np.clip(u,(20.38-passive)/response/heat,(23.62-passive)/response/cool)
        if self.name=="residual_mpc":
            if not hasattr(self,"mpc"):
                wm = np.tile([.35,1.,1.,1.,.65,0.,0.,0.],(len(room),1))
                self.mpc = Feedback(b,"Nominal MPC",wm,horizon=self.horizon)
            plan = self.mpc.act(b)
            u = plan+np.clip(u-plan,-.10,.10)
            return u.clip(-1.,1.)
        if self.name=="direct":
            # Linear policy with a forecast-conditioned target.
            u = kp*(22.+direction*head-direction*pre-room)-ff*need/6000.
        return np.clip(u,b.u-rate,b.u+rate).clip(-1.,1.)


def forecasts(b,horizon):
    bank,i = b.bank,b.i
    key = (horizon,tuple(b.tariff.hourly_prices))
    if not hasattr(bank,"tables"):
        bank.tables = {}
    if key not in bank.tables:
        # Prefix-consistent noisy forecasts. Never expose actual future loads to the controller.
        n = len(bank.cases)
        features = np.zeros((288,n,3))
        peak_load = np.zeros((288,n))
        prices = np.array([b.tariff.price(k) for k in range(288+horizon)])
        ahead = np.arange(288)[:,None]+np.arange(1,horizon+1)
        ratio = prices[ahead]/prices[:288,None]
        lead = np.argmax(ratio,axis=1)+1
        for j,case in enumerate(bank.cases):
            rng = np.random.default_rng(np.random.SeedSequence([case.seed,541]))
            idx = np.minimum(ahead,288)
            A = bank.ambient[:,j][idx]+rng.normal(0.,b.tariff.ambient_noise_c,(288,48))[:,:horizon]
            L = bank.load[:,j][idx]+rng.normal(0.,b.tariff.load_noise_w,(288,48))[:,:horizon]
            features[:,j,0] = A[:,0]
            features[:,j,1] = L[:,0]
            peak_load[:,j] = L.max(axis=1)
            demand = (220*(A-22.)+L)
            features[:,j,2] = np.where(ratio.max(axis=1)>1.2,
                (demand*(ratio>1.2)).sum(1)/np.maximum(1,(ratio>1.2).sum(1)),demand.mean(1))
        bank.tables[key] = features,lead,ratio.max(axis=1),peak_load
    f,lead,ratio,bank.future_load = bank.tables[key]
    return *f[i,b.ids].T,lead[i],ratio[i]
