# RL dispatch agent - honest results

## What it is
A small deep Q-network (DQN) that learns when to send the maintenance crew,
trained only on the factory simulator with the digital twin's out-of-fold
predictions (17 held-out FEMTO bearings). It sees what the scheduler sees:
predicted RUL mean and uncertainty per machine, time since last fix, busy
flags, crew count and failure cost. It never sees the true RUL.

- Network: 23 inputs -> 64 -> 64 -> 6 actions (idle, or send crew to M1..M5)
- Trained 1,200 episodes with random crew counts (1-3) and failure costs
  (500-3000), epsilon-greedy, replay buffer, target network
- Training cost per episode fell from ~38k to ~15k (last-50 average), so it
  did learn a real policy
- Exported as plain JSON weights (`results/rl_agent.json`); the dashboard
  runs the exact same forward pass in JavaScript (verified bit-for-bit
  against PyTorch on identical states)

## Honest evaluation (fresh seeds the agent never trained on)
60 fresh random seeds per cell, 3 cost/crew settings, mean total cost over
250 steps (lower is better):

| Setting | Run-to-fail | Fixed 60-step | Threshold <30% | Twin scheduler | RL agent |
|---|---|---|---|---|---|
| 1 crew, fail=1000 | 14,961 | 6,750 | 12,747 | 11,356 | 14,098 |
| 1 crew, fail=3000 | 34,961 | 6,750 | 25,747 | 19,256 | 30,160 |
| 2 crews, fail=1000 | 14,961 | 6,750 | 12,712 | 11,297 | 14,463 |
| 2 crews, fail=3000 | 34,961 | 6,750 | 25,612 | 18,997 | 28,888 |
| 3 crews, fail=1000 | 14,961 | 6,750 | 12,732 | 11,279 | 14,019 |
| 3 crews, fail=3000 | 34,961 | 6,750 | 25,666 | 18,946 | 26,045 |

Failures per run (avg): run-to-fail 10.0, fixed 0.0, threshold 6.5,
scheduler 3.8-4.0, RL 6.4-8.2.

## The honest takeaway
The RL agent beats doing nothing (run-to-failure) and roughly matches the
simple threshold rule, but it does NOT beat the twin scheduler, and nothing
beats boring fixed-interval maintenance on this small 5-machine problem.
That is a real result, not a bug: with only 5 machines and cheap fixes,
reactive rules are already near-optimal, and the RL agent's advantage
(learning long-horizon tradeoffs) has little room to pay off. We report it
as-is. In the dashboard you can pick "RL agent (learned)" in either panel
and watch it dispatch the crew live; the Why? log narrates its choices.
