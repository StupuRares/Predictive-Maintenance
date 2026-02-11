# Etapa 5 – Antrenarea Modelului (Rețea Neuronală)

## 1. Scop
În această etapă s-a realizat antrenarea unui model de tip rețea neuronală pentru clasificarea stării utilajelor industriale (NORMAL / WARNING / FAILURE_SOON), folosind datele procesate din etapa 3.

## 2. Hiperparametri utilizați (tabel + justificări)

| Hiperparametru | Valoare | Justificare |
|---|---:|---|
| Learning rate | [completează] | [completează] |
| Batch size | [completează] | [completează] |
| Număr epoci | [completează] | [completează] |
| Optimizer | [completează] | [completează] |
| Loss | [completează] | [completează] |
| Activări | [completează] | [completează] |

## 3. Evoluția antrenării (train vs validation)
Graficele generate sunt salvate în:
- `docs/accuracy_curve.png`
- `docs/loss_curve.png`

Observații:
- [completează 2–3 propoziții despre curbe]

## 4. Metrici pe setul de test (obligatoriu)
Rezultatele evaluării pe test set sunt salvate în `results/test_metrics.json`:

- Test accuracy: [completează]
- F1 macro: [completează]
- Precision macro: [completează]
- Recall macro: [completează]

## 5. Analiză erori în context industrial (Nivel 2)
### 5.1 Pe ce clase greșește cel mai mult modelul?
[completează]

### 5.2 Ce caracteristici ale datelor cauzează erori?
[completează]

### 5.3 Implicații industriale (False Negative vs False Positive)
[completează]

### 5.4 Măsuri corective propuse (minim 3)
[completează]
