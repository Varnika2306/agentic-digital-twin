# Agentic Digital Twin for Predictive Maintenance in Manufacturing
Sai Varnika Kandimalla (1RV24IS103), Team B109 (solo) - AI & ML project

## 1. Problem and motivation
Unplanned machine breakdowns are the costliest events in manufacturing. We build a
digital twin of machine health from vibration data that predicts remaining useful
life (RUL) with uncertainty, and a set of agents (one per machine plus a maintenance
scheduler) that plan maintenance across a simulated factory under limited crews and
spare-part constraints. We compare against run-to-failure, fixed-schedule, and
threshold-based maintenance.

## 2. Dataset and features
- FEMTO/PRONOSTIA (IEEE PHM 2012 challenge): 17 bearings run to failure under 3
  operating conditions, vibration snapshots (horizontal + vertical, 25.6 kHz, 0.1 s)
  every 10 s. Source: Hugging Face mirror odysseywt/FEMTO of the challenge data.
- Per snapshot and axis: RMS, peak, kurtosis, skewness, crest factor, spectral
  centroid, and energy in 5 frequency bands (22 features total).
- Target: RUL fraction of life remaining (1 = healthy, 0 = failed).
- Split strictly BY BEARING: train on 14 bearings, test on Bearing1_4, Bearing2_5,
  Bearing3_2 (one per operating condition). No time leakage.

## 3. Twin models and results
2-layer GRU (hidden 32) over a sliding window of 30 snapshots; 5-seed ensembles.
Physics-informed version adds a monotonicity penalty relu(HI[t+1]-HI[t]) and an
exponential degradation prior exp(-k t) with learned k per condition. The hybrid
mixes the GRU output with the learned physics curve.

| Twin | RUL RMSE (fraction of life) |
|---|---|
| Data-driven | 0.238 |
| Physics-informed | 0.2251 |
| Hybrid | 0.2176 |

Per-bearing detail (RMSE / PHM-style score):
- data: {'Bearing1_4': {'rmse': 0.1246, 'phm_score': -0.3233}, 'Bearing2_5': {'rmse': 0.2911, 'phm_score': -0.8213}, 'Bearing3_2': {'rmse': 0.2983, 'phm_score': -0.6658}}
- physics: {'Bearing1_4': {'rmse': 0.1275, 'phm_score': -0.3192}, 'Bearing2_5': {'rmse': 0.1944, 'phm_score': -0.7448}, 'Bearing3_2': {'rmse': 0.3535, 'phm_score': -0.7322}}
- hybrid: {'Bearing1_4': {'rmse': 0.0996, 'phm_score': -0.2354}, 'Bearing2_5': {'rmse': 0.3095, 'phm_score': -0.8708}, 'Bearing3_2': {'rmse': 0.2438, 'phm_score': -0.6935}}

Figure: fig1_rul_prediction.png (prediction + uncertainty), fig2_twin_ablation.png.

## 4. Simulator and agents
Factory of 5 machines; each replays a real bearing trajectory with its life stretched
or shrunk by +/-20% so episodes vary. 1 maintenance crew, maintenance takes 5 steps,
failure repair 10 steps. Cost assumptions (stated, not measured): unplanned failure
1000, planned maintenance 200, downtime 50/step, production +10/step. After repair a
machine receives a fresh bearing trajectory.

Policies: (1) run-to-failure, (2) fixed interval (60 steps), (3) RUL threshold
(tuned theta = 0.3), (4) twin-based scheduler: machine agents bid
risk = (1 - RUL_mean) + RUL_std and a coordinator assigns the limited crew to the
highest-risk bidder past gate 0.7.

## 5. Policy comparison (60 episodes, physics twin)
| Policy | Total cost | Unplanned failures | Downtime (steps) | Maintenances |
|---|---|---|---|---|
| Run-to-failure | 14957.5 | 10.0 | 99.2 | 0 |
| Fixed interval | 6750.0 | 0.0 | 75.0 | 15.0 |
| RUL threshold | 7068.3 | 0.9 | 72.1 | 12.9 |
| Twin scheduler | 7075.8 | 0.1 | 77.5 | 15.4 |

Twin-swap test (same policies, data-driven twin instead):
- threshold: cost 8762.5 vs 7068.3 with the physics twin
- scheduler: cost 8054.2 vs 7075.8 with the physics twin
A better twin produces better maintenance decisions - this links the two halves of the project.

Figures: fig3_policy_comparison.png, fig4_twin_swap.png.

## 6. Limitations and future work
- Real: FEMTO/PRONOSTIA data, features, twin models. Simulated/assumed: factory
  layout, crew limit, all cost numbers.
- Training-bearing snapshots in the mirror are decimated (~1 per 100 s); test
  bearings are at full 10 s density.
- NASA IMS second-dataset validation, MAPPO multi-agent RL, more machine types, and
  an LLM orchestrator are future work.
