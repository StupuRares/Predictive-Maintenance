# EDA Summary (Etapa 3)

**Fișier analizat:** `data/generated/machine_logs.csv`

- Număr observații: **86400**
- Număr coloane: **8**

## Missing values (% per coloană)

| missing_% |
| --- |
| 0.0 |
| 0.0 |
| 0.0 |
| 0.0 |
| 0.0 |
| 0.0 |
| 0.0 |
| 0.0 |

## Statistici descriptive (numeric)

| count | mean | median | std | min | q1 | q3 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 86400.0 | 67.5091 | 67.034 | 3.7399 | 56.965 | 64.855 | 69.695 | 91.22 |
| 86400.0 | 0.3126 | 0.2928 | 0.0925 | 0.0839 | 0.2501 | 0.3531 | 1.1517 |
| 86400.0 | 57.2166 | 57.19 | 7.8605 | 30.39 | 51.55 | 62.86 | 83.38 |
| 86400.0 | 1500.292 | 1500.3 | 8.0553 | 1464.6 | 1494.9 | 1505.7 | 1535.8 |
| 86400.0 | 1833.7218 | 1775.42 | 541.1126 | 619.08 | 1442.6475 | 2264.6025 | 3015.0 |
| 86400.0 | 0.2813 | 0.2679 | 0.1244 | 0.0189 | 0.1953 | 0.35 | 0.6384 |

## Outlieri (IQR)

| feature | outlier_count | low_IQR | high_IQR |
| --- | --- | --- | --- |
| temp_C | 1335 | 57.595 | 76.955 |
| vibration_mm_s | 3915 | 0.0956 | 0.5076 |
| load_pct | 79 | 34.585 | 79.825 |
| rpm | 640 | 1478.7 | 1521.9 |
| hours_total | 0 | 209.715 | 3497.535 |
| health_latent | 1301 | -0.0367 | 0.582 |

## Corelații (numeric)

| temp_C | vibration_mm_s | load_pct | rpm | hours_total | health_latent |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 0.902 | 0.591 | 0.066 | 0.318 | 0.873 |
| 0.902 | 1.0 | 0.386 | 0.04 | 0.322 | 0.85 |
| 0.591 | 0.386 | 1.0 | 0.121 | 0.058 | 0.159 |
| 0.066 | 0.04 | 0.121 | 1.0 | 0.005 | 0.012 |
| 0.318 | 0.322 | 0.058 | 0.005 | 1.0 | 0.352 |
| 0.873 | 0.85 | 0.159 | 0.012 | 0.352 | 1.0 |

## Probleme identificate (sinteză)
- Dataset industrial: posibil dezechilibru de clase (normal >> warning/failure).
- Scări diferite între variabile → necesară standardizare înainte de RN.
- Outlierii pot reprezenta evenimente rare → nu se elimină automat fără justificare.
- Caracteristicile derivate pot fi corelate moderat (aceeași sursă fizică).
