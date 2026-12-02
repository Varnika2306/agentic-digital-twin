"""Step 6: factory simulator. Machines replay real bearing trajectories (time-warped +/-20%).
Gymnasium-compatible API; works without gymnasium installed."""
import numpy as np, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, one level up from this file
try:
    import gymnasium as gym
    _Base = gym.Env
except Exception:
    _Base = object

# cost model (assumptions, stated in report)
COST_FAIL, COST_MAINT, COST_DOWN_STEP, PROD_PER_STEP = 1000.0, 200.0, 50.0, 10.0
MAINT_STEPS, FAIL_STEPS, CREWS = 5, 10, 1
N_MACHINES, HORIZON, BASE_LIFE = 5, 250, 100

class FactoryEnv(_Base):
    def __init__(self, pred_mode="physics", seed=0):
        self.rng = np.random.default_rng(seed)
        self.pred = dict(np.load(f"{ROOT}/results/predictions_{pred_mode}.npz"))
        self.bearings = sorted({k.split("__")[0] for k in self.pred if k.endswith("__true")})
        self.curves = {}
        for b in self.bearings:
            t = self.pred[f"{b}__true"]; m = self.pred[f"{b}__mean"]; s = self.pred[f"{b}__std"]
            x = np.linspace(0, 1, len(t))
            self.curves[b] = (x, t, m, s)
        self.reset(seed)

    def _new_machine(self):
        b = self.bearings[self.rng.integers(len(self.bearings))]
        scale = float(self.rng.uniform(0.8, 1.2))
        life = int(BASE_LIFE * scale)
        return {"bearing": b, "p": 0.0, "dp": 1.0/life, "busy": 0, "since_maint": 0}

    def _observe(self, mach):
        x, t, m, s = self.curves[mach["bearing"]]
        p = min(mach["p"], 1.0)
        return float(np.interp(p, x, m)), float(np.interp(p, x, s)), float(np.interp(p, x, t))

    def reset(self, seed=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        self.machines = [self._new_machine() for _ in range(N_MACHINES)]
        self.step_i = 0
        self.stats = {"fail_cost":0.0, "maint_cost":0.0, "downtime":0, "failures":0,
                      "maintenances":0, "unnecessary":0, "production":0.0}
        return self._obs()

    def _obs(self):
        obs = []
        for mach in self.machines:
            mean, sd, true = self._observe(mach)
            obs.append((mean, sd, mach["since_maint"], mach["busy"] > 0))
        return obs

    def step(self, maintain):
        """maintain: set of machine indices to START maintenance on this step."""
        crews_free = CREWS - sum(1 for m in self.machines if m["busy"] > 0 and m["maint"])
        for i in maintain:
            mach = self.machines[i]
            if mach["busy"] == 0 and crews_free > 0:
                mach["busy"], mach["maint"] = MAINT_STEPS, True
                crews_free -= 1
                _, _, true = self._observe(mach)
                self.stats["maintenances"] += 1
                self.stats["maint_cost"] += COST_MAINT
                if true > 0.5: self.stats["unnecessary"] += 1
        for i, mach in enumerate(self.machines):
            if mach["busy"] > 0:
                mach["busy"] -= 1
                self.stats["downtime"] += 1
                if mach["busy"] == 0:
                    self.machines[i] = self._new_machine()   # fresh bearing after repair
                continue
            mach["p"] += mach["dp"]; mach["since_maint"] += 1
            if mach["p"] >= 1.0:                              # unplanned failure
                self.stats["failures"] += 1
                self.stats["fail_cost"] += COST_FAIL
                mach["busy"], mach["maint"] = FAIL_STEPS, False
                mach["p"] = 1.0
            else:
                self.stats["production"] += PROD_PER_STEP
        self.step_i += 1
        return self._obs(), self.step_i >= HORIZON

    def total_cost(self):
        s = self.stats
        return s["fail_cost"] + s["maint_cost"] + s["downtime"]*COST_DOWN_STEP
