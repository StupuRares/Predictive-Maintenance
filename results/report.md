# Predictive Maintenance — Raport scurt

## Date & Split

- Total rânduri: **86290**

- Train/Val/Test: **70/15/15**

- Distribuție clase (train): `{'0': {'count': 44388, 'pct': 73.48763285983908}, '1': {'count': 14203, 'pct': 23.514122048938777}, '2': {'count': 1811, 'pct': 2.9982450912221448}}`


## Antrenare model (DL)

- Epoci rulate: **30**

- Val accuracy final: **0.9955**

- Val loss final: **0.0110**


## Risk score & Decizie (upgrade)

- Risk score ∈ [0,1] calculat din probabilități softmax: `risk = 0.5*P(warning) + 1.0*P(failure)`

- Praguri acțiune: `<0.30 normal`, `0.30–0.60 inspecție`, `>=0.60 oprire planificată`

- Risk score mediu global: **0.149**

- Risk score max global: **1.000**


## Grafice

- docs/risk_score_distribution_log.png
