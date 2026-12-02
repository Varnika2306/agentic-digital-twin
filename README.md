# Agentic Digital Twin for Predictive Maintenance in Manufacturing
Sai Varnika Kandimalla, Team B109 - AI & ML project, RVCE

## One-page run guide (live demo)

Setup once (2-3 min):
    pip install -r requirements.txt

Demo 1 - the twin predicts remaining useful life on a bearing it never saw in training:
    python3 demo.py twin              # held-out Bearing1_4, opens demo_rul.png
    python3 demo.py twin Bearing2_5   # any other bearing

Demo 2 - factory simulation: 4 maintenance policies compared live (30 episodes each):
    python3 demo.py factory           # prints table, saves demo_factory.png

Demo 3 - interactive control-room dashboard (opens in the browser, fully offline):
    python3 demo.py dashboard         # writes dashboard.html and opens it
Pick what each machine replays, inject failures, move cost/crew sliders live,
compare policies side by side, and read the coordinator's "Why?" explanations.
Five policies in the dropdowns: run-to-failure, fixed interval, threshold,
twin scheduler, and a trained RL agent (see results/RL_RESULTS.md for its
honest evaluation - it beats run-to-failure but not the twin scheduler).
Also in the dashboard: early-warning alerts (amber/red), a click-a-machine
inspector with the RL agent's live Q-values, scenario presets, and a
control-room chat that answers questions and takes orders ("break machine 3",
"send crew to M2"). The chat is an offline rule bot by default; pick Gemini
or Grok in its brain selector and paste your own API key for real AI answers
(key lives in the tab only, rule bot is the automatic fallback).
Live version: https://varnika2306.github.io/agentic-digital-twin/
Frozen fallback copy (no AI mode): https://varnika2306.github.io/agentic-digital-twin/stable.html

Demo 4 - the same factories as an auto-playing matplotlib animation:
    python3 demo.py movie             # ~50s window, saves demo_dashboard.png

Both run in a few seconds on a normal laptop: pretrained weights are in results/models/,
features are cached in data/features.csv. Nothing is downloaded at demo time.

## What is where
- data/features.csv          cached vibration features (12,247 snapshots, 17 bearings)
- src/extract_features.py    Step 1-2: raw FEMTO/PRONOSTIA data -> features
- src/train_one.py           Steps 3-5: trains one twin (data / physics / hybrid, 5 seeds)
- src/finalize_twins.py      twin metrics + cached predictions
- sim/factory.py             Step 6: factory simulator (cost model at top of file)
- sim/policies.py            Step 7: run-to-failure, fixed interval, threshold, twin scheduler
- src/run_experiments.py     Step 8: tuning + 60-episode comparison + twin-swap test
- src/make_figures.py        report figures
- results/                   metrics JSON, figures, pretrained weights

## Retraining from scratch (optional)
    python3 src/train_one.py physics 0     # ~30s per model on CPU
    python3 src/finalize_twins.py physics
    python3 src/run_experiments.py tune && python3 src/run_experiments.py run
    python3 src/make_figures.py

## Data source
FEMTO/PRONOSTIA (IEEE PHM 2012 bearing challenge), via the Hugging Face mirror
odysseywt/FEMTO. Raw CSV (1.3 GB) is not included in this folder; the extracted
features are, and they are all the demo needs.

## v2: reviewer-driven validation (December 2026)

The v2/ folder adds the follow-up experiments a reviewer asked for. Headline findings,
all out-of-fold (details in v2/RESULTS_V2.md):

- Leave-one-bearing-out CV (17 folds x 3 seeds): data RMSE 0.265+-0.075,
  physics 0.300+-0.133, hybrid 0.273+-0.150 (best median 0.203). Wilcoxon paired
  tests show no significant pairwise difference at n=17. The v1 "physics wins"
  result held on 3 test bearings but does not survive full CV; v2 says so plainly.
- Policy sweeps (27 cells: degradation variability x failure cost x crew count):
  the twin scheduler beats the plain threshold policy in all 27 cells and is the
  best condition-based policy. Fixed-interval maintenance is cheapest overall in
  every cell, so we do not claim to beat it.
- Out-of-fold twin swap: the physics twin cuts scheduler cost ~13% vs the data
  twin (12,743 -> 11,038 in the base cell). "Better twin -> better decisions"
  survives honest evaluation for the scheduler.
- Decimation check: all 17 FEMTO bearings in the mirror are uniformly sampled at
  10 s / 100 s; the suspected decimation mismatch did not exist.

The live demo (demo.py) is unchanged and still runs against the v1 models.
