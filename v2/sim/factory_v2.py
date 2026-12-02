"""Step 6 v2: parametrized factory simulator driven by OUT-OF-FOLD twin predictions."""
import numpy as np, os

ROOT = os.path.expanduser("~/aiml-project-v2")
COST_MAINT, COST_DOWN_STEP, PROD_PER_STEP = 200.0, 50.0, 10.0
MAINT_STEPS, FAIL_STEPS = 5, 10
N_MACHINES, HORIZON, BASE_LIFE = 5, 250, 100

class FactoryEnv:
    def __init__(self, pred="physics", seed=0, life_var=0.2, cost_fail=1000.0, crews=1):
        self.rng = np.random.default_rng(seed)
        self.pred = dict(np.load(f"{ROOT}/results/predictions_oof_{pred}.npz"))
        self.bearings = sorted({k.split("__")[0] for k in self.pred if k.endswith("__true")})
        self.curves = {}
        for b in self.bearings:
            t = self.pred[f"{b}__true"]; m = self.pred[f"{b}__mean"]; s = self.pred[f"{b}__std"]
            x = np.linspace(0, 1, len(t))
            self.curves[b] = (x, t, m, s)
        self.life_var, self.cost_fail, self.crews = life_var, cost_fail, crews
        self.reset(seed)

    def _new_machine(self):
        b = self.bearings[self.rng.integers(len(self.bearings))]
        scale = float(self.rng.uniform(1-self.life_var, 1+self.life_var))
        return {"bearing": b, "p": 0.0, "dp": 1.0/int(BASE_LIFE*scale), "busy": 0, "since_maint": 0}

    def _observe(self, mach):
        x, t, m, s = self.curves[mach["bearing"]]
        p = min(mach["p"], 1.0)
        return float(np.interp(p, x, m)), float(np.interp(p, x, s)), float(np.interp(p, x, t))

    def reset(self, seed=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        self.machines = [self._new_machine() for _ in range(N_MACHINES)]
        self.step_i = 0
        self.stats = {"fail_cost":0.0,"maint_cost":0.0,"downtime":0,"failures":0,
                      "maintenances":0,"unnecessary":0,"production":0.0}
        return self._obs()

    def _obs(self):
        return [(*self._observe(m)[:2], m["since_maint"], m["busy"] > 0) for m in self.machines]

    def step(self, maintain):
        crews_free = self.crews - sum(1 for m in self.machines if m["busy"] > 0 and m.get("maint"))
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
                    self.machines[i] = self._new_machine()
                continue
            mach["p"] += mach["dp"]; mach["since_maint"] += 1
            if mach["p"] >= 1.0:
                self.stats["failures"] += 1
                self.stats["fail_cost"] += self.cost_fail
                mach["busy"], mach["maint"] = FAIL_STEPS, False
                mach["p"] = 1.0
            else:
                self.stats["production"] += PROD_PER_STEP
        self.step_i += 1
        return self._obs(), self.step_i >= HORIZON

    def total_cost(self):
        s = self.stats
        return s["fail_cost"] + s["maint_cost"] + s["downtime"]*COST_DOWN_STEP
