"""Step 7: the four maintenance policies."""
def run_to_failure(obs, env):
    return set()

class FixedInterval:
    def __init__(self, N=60): self.N = N
    def __call__(self, obs, env):
        return {i for i, o in enumerate(obs) if not o[3] and o[2] >= self.N}

class Threshold:
    def __init__(self, theta=0.25): self.theta = theta
    def __call__(self, obs, env):
        return {i for i, o in enumerate(obs) if not o[3] and o[0] < self.theta}

class TwinScheduler:
    """Multi-agent planner: machine agents bid risk = (1 - rul_mean) + std;
       central coordinator assigns the limited crew to the highest-risk machine past the gate."""
    def __init__(self, gate=0.75): self.gate = gate
    def __call__(self, obs, env):
        cands = [( (1-o[0]) + o[1], i) for i, o in enumerate(obs) if not o[3]]
        cands = [c for c in cands if c[0] > self.gate]
        if not cands: return set()
        cands.sort(reverse=True)
        return {cands[0][1]}
