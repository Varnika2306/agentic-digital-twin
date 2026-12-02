# What to say in the demo (2-3 min)

1. The problem (15s)
"Factories lose money when machines break unexpectedly. I built a digital twin that
predicts how much life a machine has left from its vibration, and a team of agents
that plans maintenance around limited repair crews."

2. The data (20s)
"Real run-to-failure data from the FEMTO/PRONOSTIA bearing challenge: 17 bearings
vibrated until they died, a snapshot every 10 seconds. I extract standard vibration
features - RMS, kurtosis, crest factor, spectral bands - from both axes."
KEY POINT: "I split by bearing, never by time, so the model is tested on machines
it has never seen. No future leakage."

3. Demo 1 - the twin (40s)  [run: python3 demo.py twin]
"This is the twin predicting remaining life on a bearing it never saw. The shaded
band is uncertainty from a 5-model ensemble."
"The twin is physics-informed: I penalize health increases, because degradation only
goes one way, and I add an exponential degradation prior. Ablation: data-driven 0.238,
physics-informed 0.225, hybrid 0.218 RMSE - physics makes it better AND more physical."

4. Demo 2 - the agents (60s)  [run: python3 demo.py factory]
"Now the twin drives a simulated factory: 5 machines, each replaying a real bearing's
failure, but only ONE maintenance crew. Four policies:
run-to-failure, fixed schedule, simple RUL threshold, and my twin-based scheduler
where each machine bids a risk score and a coordinator assigns the crew."
"Run-to-failure costs ~15,000 with 10 breakdowns. The twin scheduler cuts that to
~7,000 with almost zero unplanned failures - it trades cheap planned maintenance for
expensive emergency repairs."
"And when I swap the physics twin for the plain data-driven twin under the SAME
policy, cost goes UP by ~1,000-1,700 - a better twin literally makes better decisions."

5. Honest limitations (20s)
"The data and the twin are real; the factory layout and costs are assumed - I state
them in the report. Next steps: NASA IMS dataset as a second validation, MARL agents
(MAPPO) instead of the greedy scheduler, and more machine types."
