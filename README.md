# Agentic Digital Twin for Predictive Maintenance in Manufacturing
Sai Varnika Kandimalla (1RV24IS103), Team B109 - AI & ML project, RVCE

## One-page run guide (live demo)

Setup once (2-3 min):
    pip install -r requirements.txt

Demo 1 - the twin predicts remaining useful life on a bearing it never saw in training:
    python3 demo.py twin              # held-out Bearing1_4, opens demo_rul.png
    python3 demo.py twin Bearing2_5   # any other bearing

Demo 2 - factory simulation: 4 maintenance policies compared live (30 episodes each):
    python3 demo.py factory           # prints table, saves demo_factory.png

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
