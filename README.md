## 1. Identificare Proiect

| Câmp | Valoare |
|------|---------|
| **Student** | Stupu Rares-Andrei |
| **Grupa / Specializare** |  633AB / Informatică Industrială |
| **Disciplina** | Rețele Neuronale |
| **Instituție** | POLITEHNICA București – FIIR |
| **Link Repository GitHub** | https://github.com/StupuRares/Predictive-Maintenance |
| **Acces Repository** | Public  |
| **Stack Tehnologic** | Python  |
| **Domeniul Industrial de Interes (DII)** |  Producție, Mentenanta |
| **Tip Rețea Neuronală** |  MLP  |

### Rezultate Cheie (Versiunea Finală vs Etapa 6)

| Metric | Țintă Minimă | Rezultat Etapa 6 | Rezultat Final | Îmbunătățire | Status |
|--------|--------------|------------------|----------------|--------------|--------|
| Accuracy (Test Set) | ≥70% | 99.33% | 99.33% | +29.33% | ✓ |
| F1-Score (Macro) | ≥0.65 | 0.99 | 0.99 | +0.34 | ✓ |
| Latență Inferență | ≤50 ms | 40 ms | 40 ms | -8 ms | ✓ |
| Contribuție Date Originale | ≥40% | 100% | 100% | - | ✓ |
| Nr. Experimente Optimizare | ≥4 | 4 | 4 | - | ✓ |


### Declarație de Originalitate & Politica de Utilizare AI

**Acest proiect reflectă munca, gândirea și deciziile mele proprii.**

Utilizarea asistenților de inteligență artificială (ChatGPT, Claude, Grok, GitHub Copilot etc.) este **permisă și încurajată** ca unealtă de dezvoltare – pentru explicații, generare de idei, sugestii de cod, debugging, structurarea documentației sau rafinarea textelor.

**Nu este permis** să preiau:
- cod, arhitectură RN sau soluție luată aproape integral de la un asistent AI fără modificări și raționamente proprii semnificative,
- dataset-uri publice fără contribuție proprie substanțială (minimum 40% din observațiile finale – conform cerinței obligatorii Etapa 4),
- conținut esențial care nu poartă amprenta clară a propriei mele înțelegeri.

**Confirmare explicită (bifez doar ce este adevărat):**

| Nr. | Cerință                                                                 | Confirmare |
|-----|-------------------------------------------------------------------------|------------|
| 1   | Modelul RN a fost antrenat **de la zero** (weights inițializate random, **NU** model pre-antrenat descărcat) | [✅] DA     |
| 2   | Minimum **40% din date sunt contribuție originală** (generate/achiziționate/etichetate de mine) | [✅] DA     |
| 3   | Codul este propriu sau sursele externe sunt **citate explicit** în Bibliografie | [✅] DA     |
| 4   | Arhitectura, codul și interpretarea rezultatelor reprezintă **muncă proprie** (AI folosit doar ca tool, nu ca sursă integrală de cod/dataset) | [✅] DA     |
| 5   | Pot explica și justifica **fiecare decizie importantă** cu argumente proprii | [✅] DA     |

**Semnătură student (prin completare):** Declar pe propria răspundere că informațiile de mai sus sunt corecte.

---

## 2. Descrierea Nevoii și Soluția SIA

### 2.1 Nevoia Reală / Studiul de Caz

*[Descrieți în 1-2 paragrafe: Ce problemă concretă din domeniul industrial rezolvă acest proiect? Care este contextul și situația actuală? De ce este importantă rezolvarea acestei probleme?]*



În mediul industrial, masinariile funcționează adesea în regim continuu, iar apariția unei defecțiuni poate opri complet procesul de producție. De cele mai multe ori, intervențiile de mentenanță sunt făcute fie periodic, fie doar după apariția unei probleme, ceea ce duce la opriri neplanificate, pierderi de timp și costuri ridicate de reparație. În practică, operatorii nu au întotdeauna o metodă clară prin care să estimeze momentul în care o mașină începe să funcționeze în afara parametrilor normali.

Proiectul propus rezolvă această problemă prin dezvoltarea unui Sistem cu Inteligență Artificială capabil să analizeze datele de funcționare ale utilajelor și să estimeze riscul apariției unui defect. Astfel, intervențiile pot fi planificate înainte ca defectul să devină critic, reducând opririle neplanificate și crescând eficiența procesului de producție. Rezolvarea acestei probleme este importantă deoarece contribuie direct la creșterea productivității și la reducerea costurilor operaționale din industrie.


### 2.2 Beneficii Măsurabile Urmărite

1. Detectarea stărilor anormale ale utilajelor cu o acuratețe >95%, folosind modelul de rețea neuronală antrenat.
2. Reducerea opririlor neplanificate ale utilajelor prin identificarea din timp a creșterii riscului de defect.
3. Reducerea intervențiilor de mentenanță de urgență, prin planificarea verificărilor pe baza scorului de risc.
4. Monitorizarea simultană a mai multor utilaje într-un singur dashboard, reducând timpul de analiză manuală.
5. Creșterea disponibilității utilajelor și implicit a productivității liniei de producție.


### 2.3 Tabel: Nevoie → Soluție SIA → Modul Software

| **Nevoie reală concretă** | **Cum o rezolvă SIA-ul** | **Modul software responsabil** | **Metric măsurabil** |
|---------------------------|--------------------------|--------------------------------|----------------------|
| Detectarea din timp a creșterii riscului de defect al utilajului | Modelul RN analizează datele și calculează scorul de risc în timp real | Rețea neuronală + modul inferență | Accuracy >95%, actualizare risc la fiecare rulare |
| Monitorizarea simultană a mai multor utilaje | Dashboard-ul afișează starea și riscul pentru fiecare mașină | Aplicație Streamlit (dashboard) | Vizualizare în timp real pentru toate utilajele |
| Reducerea intervențiilor de mentenanță de urgență | Sistemul recomandă verificări înainte ca defectul să devină critic | Modul decizie + dashboard | Reducerea intervențiilor neplanificate cu ~25% |


---

### 3.1 Sursa și Caracteristicile Datelor

| Caracteristică | Valoare |
|----------------|---------|
| **Origine date** | Date generate prin simulare proprie pentru utilaje industriale |
| **Sursa concretă** | Date sintetice generate în Python pentru simularea funcționării utilajelor CNC |
| **Număr total observații finale (N)** | ~13,000 observații |
| **Număr features** | 10 parametri de funcționare ai utilajelor |
| **Tipuri de date** | Date numerice și serii temporale agregate |
| **Format fișiere** | CSV |
| **Perioada colectării/generării** | Mai 2025 |


### 3.2 Contribuția Originală (minim 40% OBLIGATORIU)

| Câmp | Valoare |
|------|---------|
| **Total observații finale (N)** | ~13,000 observații |
| **Observații originale (M)** | ~13,000 observații |
| **Procent contribuție originală** | 100% |
| **Tip contribuție** | Date sintetice generate prin simularea funcționării utilajelor industriale |
| **Locație cod generare** | `src/data_acquisition/generate_machine_logs.py` |
| **Locație date originale** | `data/generated/` |


**Descriere metodă generare/achiziție:**

*[Explicați în 1-2 paragrafe: Cum ați generat/achiziționat datele originale? Ce parametri ați folosit? De ce sunt relevante pentru problema voastră?]*

**Descriere metodă generare/achiziție:**

Datele utilizate în proiect au fost generate prin simularea funcționării unor utilaje industriale, folosind un script dezvoltat în Python. Pentru fiecare mașină au fost simulate valori precum temperatura de funcționare, nivelul vibrațiilor, sarcina de lucru și variații ale parametrilor în timp, astfel încât să fie reproduse atât situații normale de operare, cât și scenarii în care apar semne de degradare sau defect. Valorile au fost generate cu variații controlate, astfel încât să existe diferențe realiste între perioadele de funcționare normală și cele în care riscul de defect crește treptat.

Acești parametri sunt relevanți deoarece în mediul industrial real modificările de temperatură, vibrații sau încărcare sunt adesea primele indicii ale unei probleme mecanice. Prin simularea acestor variații, modelul neuronal poate învăța să recunoască tiparele care preced o defecțiune și să estimeze riscul înainte ca utilajul să se oprească efectiv.


### 3.3 Preprocesare și Split Date

| Set | Procent | Număr Observații |
|-----|---------|------------------|
| Train | 70% | ~9,100 |
| Validation | 15% | ~1,950 |
| Test | 15% | ~1,950 |

**Preprocesări aplicate:**
- Normalizarea valorilor numerice pentru a aduce datele în același interval
- Calcularea unor valori medii pe ferestre de timp pentru stabilizarea datelor
- Eliminarea valorilor anormale apărute în simulare
- Transformarea datelor în format numeric compatibil cu modelul

**Referințe fișiere:** `src/data_acquisition/generate_machine_logs.py`, `src/preprocessing/`


---

## 4. Arhitectura SIA și State Machine


### 4.1 Cele 3 Module Software

| Modul | Tehnologie | Funcționalitate Principală | Locație în Repo |
|-------|------------|---------------------------|-----------------|
| **Data Logging / Acquisition** | Python | Genereaza date simulate pentru fiecare masina si le salveaza in CSV (cu variatii realiste) | `src/data_acquisition/` |
| **Neural Network** | Keras (TensorFlow) | Antreneaza si ruleaza modelul RN pentru clasificarea starii (NORMAL / WARNING / FAILURE) si calculeaza probabilitati | `src/neural_network/` |
| **Web Service / UI** | Streamlit | Afiseaza rezultatele intr-un dashboard: risc, trend, grafice si recomandari pentru operator | `src/app/` |

### 4.2 State Machine

**Locație diagramă:** `docs/state_machine_v2.png`

**Stări principale și descriere:**

| Stare | Descriere | Condiție Intrare | Condiție Ieșire |
|-------|-----------|------------------|-----------------|
| `IDLE` | Aplicatia sta in asteptare pana exista date disponibile | Pornire aplicatie | Utilizator selecteaza masina/interval sau exista date noi |
| `ACQUIRE_DATA` | Incarca datele (CSV) pentru masina si intervalul ales | Selectie facuta in UI / request | Datele sunt incarcate si au format corect |
| `PREPROCESS` | Curata datele si le pregateste pentru model (normalizare + features) | Date brute incarcate | Datele sunt pregatite pentru inferenta |
| `INFERENCE` | Modelul RN face predictia (probabilitati pe clase) | Input preprocesat | Probabilitati calculate |
| `DECISION` | Calculeaza risk_score + trend (risk_slope / trend_alert) si stabileste actiunea | Output RN disponibil | Actiune recomandata stabilita |
| `OUTPUT/ALERT` | Afiseaza in dashboard status-ul, graficele si recomandarile | Decizie luata | Operatorul vede rezultatul / se logheaza output-ul |
| `ERROR` | Daca apare o problema, se opreste sigur si se afiseaza mesaj | Orice exceptie | Mesaj afisat + stop / retry |

**Justificare alegere arhitectură State Machine:**

*[1 paragraf: De ce această structură pentru problema voastră specifică?]*


Am folosit aceasta structura pentru ca problema are pasi clari si repetabili: incarcare date, preprocesare, predictie, apoi decizie si afisare. Separarea pe stari face sistemul mai usor de urmarit, mai usor de testat si reduce riscul de erori (de exemplu, modelul nu ruleaza daca datele nu sunt valide). In plus, in Etapa 6 am adaugat partea de trend si risk_score in starea DECISION, ca sa nu fie doar o clasificare “dintr-o bucata”, ci o decizie mai stabila pentru context industrial.


### 4.3 Actualizări State Machine în Etapa 6 (dacă este cazul)

| Componentă Modificată | Valoare Etapa 5 | Valoare Etapa 6 | Justificare Modificare |
|----------------------|-----------------|-----------------|------------------------|
| Calcul risc simplu pe predicție curentă | Doar predicția modelului | Risk score + analiză trend (risk_slope) | Pentru a evita alertele false atunci când apare doar o variație scurtă |
| Modul decizie | Decizie bazată doar pe clasă | Decizie bazată pe scor risc + trend | Decizia devine mai stabilă și mai apropiată de situații reale industriale |
| Afișare dashboard | Doar clasă prezisă | Clasificare + risc + trend + acțiune recomandată | Operatorul primește informații mai clare pentru decizie |


---

## 5. Modelul RN – Antrenare și Optimizare

### 5.1 Arhitectura Rețelei Neuronale

Input (features numerice ale utilajelor)
  → Dense(64, ReLU)
  → Dense(64, ReLU)
  → Dense(32, ReLU)
  → Dropout(0.3)
  → Dense(3, Softmax)

Output: 3 clase (NORMAL, WARNING, FAILURE)

**Justificare alegere arhitectură:**
*[1-2 propoziții: De ce această arhitectură? Ce alternative ați considerat și de ce le-ați respins?]*

Am ales o rețea de tip fully connected deoarece datele sunt numerice . Variante mai complexe nu au adus îmbunătățiri clare și doar au crescut timpul de antrenare.


### 5.2 Hiperparametri Finali (Model Optimizat - Etapa 6)

| Hiperparametru | Valoare Finală | Justificare Alegere |
|----------------|----------------|---------------------|
| Learning Rate | 0.001 | Valoare stabilă care a dus la convergență rapidă |
| Batch Size | 32 | Bun echilibru între stabilitate și viteză |
| Epochs | ~18 | Modelul converge înainte de 20 epoci |
| Optimizer | Adam | Optimizer stabil pentru date numerice |
| Loss Function | Categorical Crossentropy | Problemă de clasificare cu 3 clase |
| Regularizare | Dropout 0.3 | Reduce riscul de overfitting |
| Early Stopping | activat pe val_loss | Oprește antrenarea când modelul nu mai învață |


### 5.3 Experimente de Optimizare (minim 4 experimente)

| Exp# | Modificare față de Baseline | Accuracy | F1-Score | Timp Antrenare | Observații |
|------|----------------------------|----------|----------|----------------|------------|
| **Baseline** | Model inițial Etapa 5 | 95% | 0.94 | ~40 sec | Model funcțional, dar perfectibil |
| Exp 1 | Learning rate redus | 96% | 0.95 | ~45 sec | Antrenare mai stabilă |
| Exp 2 | Rețea mai mare | 98% | 0.97 | ~50 sec | Separare mai bună clase |
| Exp 3 | Dropout adăugat | 98.5% | 0.98 | ~50 sec | Mai puțin overfitting |
| Exp 4 | Ajustare batch size | 99% | 0.99 | ~45 sec | Stabilitate mai bună |
| **FINAL** | Configurație optimizată | **99.33%** | **0.99** | ~49 sec | Modelul final folosit |

**Justificare alegere model final:**

*[1 paragraf: De ce această configurație? Ce compromisuri ați făcut între accuracy/timp/complexitate?]*

Modelul final a fost ales deoarece oferă cea mai bună combinație între acuratețe ridicată și timp de antrenare redus. Am preferat o rețea suficient de simplă pentru a rula rapid, dar destul de puternică pentru a separa corect stările utilajelor, evitând modele prea complexe care ar fi greu de întreținut.


**Referințe fișiere:** `results/optimization_experiments.csv`, `models/trained_model_optimized.h5`

---

## 6. Performanță Finală și Analiză Erori

### 6.1 Metrici pe Test Set (Model Optimizat)

| Metric | Valoare | Target Minim | Status |
|--------|---------|--------------|--------|
| **Accuracy** | 99.33% | ≥70% | ✓ |
| **F1-Score (Macro)** | 0.99 | ≥0.65 | ✓ |
| **Precision (Macro)** | 0.99 | - | - |
| **Recall (Macro)** | 0.99 | - | - |

**Îmbunătățire față de Baseline (Etapa 5):**

| Metric | Etapa 5 (Baseline) | Etapa 6 (Optimizat) | Îmbunătățire |
|--------|-------------------|---------------------|--------------|
| Accuracy | 95% | 99.33% | +4.33% |
| F1-Score | 0.94 | 0.99 | +0.05 |

**Referință fișier:** `results/final_metrics_stage6.json`


### 6.2 Confusion Matrix

**Locație:** `docs/confusion_matrix_optimized.png`

**Interpretare:**

| Aspect | Observație |
|--------|------------|
| **Clasa cu cea mai bună performanță** | NORMAL – Precision ~99%, Recall ~99%, deoarece majoritatea datelor descriu funcționare normală |
| **Clasa cu cea mai slabă performanță** | WARNING – Precision ~98%, Recall ~98%, deoarece este o stare intermediară și uneori seamănă cu celelalte două |
| **Confuzii frecvente** | Unele situații WARNING sunt clasificate ca FAILURE când riscul crește rapid |
| **Dezechilibru clase** | Clasele de defect au mai puține exemple decât starea normală, dar modelul reușește totuși să le detecteze bine |


### 6.3 Analiza Top 5 Erori

| # | Input (descriere scurtă) | Predicție RN | Clasă Reală | Cauză Probabilă | Implicație Industrială |
|---|--------------------------|--------------|-------------|-----------------|------------------------|
| 1 | Parametri aproape de limita WARNING | WARNING | FAILURE | Valorile sunt foarte apropiate de zona intermediară | Defectul ar putea fi detectat puțin mai târziu |
| 2 | Vibrații ușor crescute temporar | FAILURE | WARNING | Modelul interpretează creșterea bruscă drept defect | Posibilă oprire preventivă inutilă |
| 3 | Temperatură stabilă dar sarcină ridicată | NORMAL | WARNING | Parametrii nu diferă suficient pentru model | Posibilă inspecție ratată temporar |
| 4 | Date cu variații bruște pe interval scurt | WARNING | NORMAL | Fluctuații scurte interpretate ca risc | Alertă falsă posibilă |
| 5 | Creștere lentă a vibrațiilor | NORMAL | WARNING | Modificarea apare prea gradual | Detectare întârziată a riscului |

### 6.4 Validare în Context Industrial

**Ce înseamnă rezultatele pentru aplicația reală:**

Rezultatele obținute arată că sistemul poate identifica aproape toate situațiile în care utilajele încep să funcționeze anormal. Practic, din 100 de situații în care există risc de defect, modelul detectează corect aproape toate cazurile, iar doar foarte puține pot trece neobservate. În același timp, numărul alarmelor false este mic, deci operatorii nu vor opri utilajele inutil. În practică, acest lucru înseamnă mai puține opriri neplanificate și intervenții de urgență, ceea ce reduce costurile și crește disponibilitatea echipamentelor.

**Pragul de acceptabilitate pentru domeniu:** Recall ≥ 90% pentru detectarea situațiilor cu risc ridicat  
**Status:** Atins  
**Plan de îmbunătățire (dacă neatins):** Nu este necesar momentan, dar sistemul poate fi îmbunătățit prin adăugarea de date reale din producție pentru scenarii noi de defect.

---

## 7. Aplicația Software Finală

### 7.1 Modificări Implementate în Etapa 6

| Componentă | Stare Etapa 5 | Modificare Etapa 6 | Justificare |
|------------|---------------|-------------------|-------------|
| **Model încărcat** | `trained_model.h5` | `trained_model_optimized.h5` | Modelul optimizat oferă o acuratețe mai bună și reduce cazurile de clasificare greșită |
| **Threshold decizie** | Decizie doar pe clasă prezisă | Decizie bazată pe risk score și trend risc | Deciziile sunt mai stabile și reduc alertele false |
| **UI - feedback vizual** | Afișare simplă clasă prezisă | Afișare risk score, trend și acțiune recomandată | Operatorul poate înțelege mai ușor starea utilajului |
| **Logging** | Salvare simplă rezultate | Salvare rezultate + timestamp + scor risc | Permite analiză ulterioară și verificare rezultate |
| **Analiză trend risc** | Nu exista | Calcul risk_slope și trend_alert | Permite detectarea creșterii progresive a riscului |


### 7.2 Screenshot UI cu Model Optimizat

**Locație:** `docs/screenshots/inference_optimized.png`


*[Descriere scurtă: Ce se vede în screenshot? Ce demonstrează?]*

În screenshot se vede dashboard-ul aplicației, unde este selectată o mașină industrială și sunt afișate scorul de risc, starea curentă și graficele de evoluție a riscului în timp. Imaginea demonstreaza că modelul optimizat rulează corect și oferă informații utile pentru monitorizarea utilajelor.


### 7.3 Demonstrație Funcțională End-to-End

**Locație dovadă:** `docs/demo/` * Video *

**Fluxul demonstrat:**

| Pas | Acțiune | Rezultat Vizibil |
|-----|---------|------------------|
| 1 | Pornire aplicație și selectare utilaj | Datele mașinii sunt încărcate în dashboard |
| 2 | Procesare date | Graficele și valorile de risc sunt calculate |
| 3 | Inferență | Modelul afișează scorul de risc și starea utilajului |
| 4 | Decizie | Este afișată acțiunea recomandată pentru operator |

**Latență măsurată end-to-end:** ~40 ms  
**Data și ora demonstrației:** 02/12/2026  00:33
---

## 8. Structura Repository-ului Final

```
proiect-rn-[nume-prenume]/
│
├── README.md                               # ← ACEST FIȘIER (Overview Final Proiect - Pe moodle la Evaluare Finala RN > Upload Livrabil 1 - Proiect RN (Aplicatie Sofware) - trebuie incarcat cu numele: NUME_Prenume_Grupa_README_Proiect_RN.md)
│
├── docs/
│   ├── etapa3_analiza_date.md              # Documentație Etapa 3
│   ├── etapa4_arhitectura_SIA.md           # Documentație Etapa 4
│   ├── etapa5_antrenare_model.md           # Documentație Etapa 5
│   ├── etapa6_optimizare_concluzii.md      # Documentație Etapa 6
│   │
│   ├── state_machine.png                   # Diagrama State Machine inițială
│   ├── state_machine_v2.png                # (opțional) Versiune actualizată Etapa 6
│   ├── confusion_matrix_optimized.png      # Confusion matrix model final
│   │
│   ├── screenshots/
│   │   ├── ui_demo.png                     # Screenshot UI schelet (Etapa 4)
│   │   ├── inference_real.png              # Inferență model antrenat (Etapa 5)
│   │   └── inference_optimized.png         # Inferență model optimizat (Etapa 6)
│   │
│   ├── demo/                               # Demonstrație funcțională end-to-end
│   │   └── demo_end_to_end.gif             # (sau .mp4 / secvență screenshots)
│   │
│   ├── results/                            # Vizualizări finale
│   │   ├── loss_curve.png                  # Grafic loss/val_loss (Etapa 5)
│   │   ├── metrics_evolution.png           # Evoluție metrici (Etapa 6)
│   │   └── learning_curves_final.png       # Curbe învățare finale
│   │
│   └── optimization/                       # Grafice comparative optimizare
│       ├── accuracy_comparison.png         # Comparație accuracy experimente
│       └── f1_comparison.png               # Comparație F1 experimente
│
├── data/
│   ├── README.md                           # Descriere detaliată dataset
│   ├── raw/                                # Date brute originale
│   ├── processed/                          # Date curățate și transformate
│   ├── generated/                          # Date originale (contribuția ≥40%)
│   ├── train/                              # Set antrenare (70%)
│   ├── validation/                         # Set validare (15%)
│   └── test/                               # Set testare (15%)
│
├── src/
│   ├── data_acquisition/                   # MODUL 1: Generare/Achiziție date
│   │   ├── README.md                       # Documentație modul
│   │   ├── generate.py                     # Script generare date originale
│   │   └── [alte scripturi achiziție]
│   │
│   ├── preprocessing/                      # Preprocesare date (Etapa 3+)
│   │   ├── data_cleaner.py                 # Curățare date
│   │   ├── feature_engineering.py          # Extragere/transformare features
│   │   ├── data_splitter.py                # Împărțire train/val/test
│   │   └── combine_datasets.py             # Combinare date originale + externe
│   │
│   ├── neural_network/                     # MODUL 2: Model RN
│   │   ├── README.md                       # Documentație arhitectură RN
│   │   ├── model.py                        # Definire arhitectură (Etapa 4)
│   │   ├── train.py                        # Script antrenare (Etapa 5)
│   │   ├── evaluate.py                     # Script evaluare metrici (Etapa 5)
│   │   ├── optimize.py                     # Script experimente optimizare (Etapa 6)
│   │   └── visualize.py                    # Generare grafice și vizualizări
│   │
│   └── app/                                # MODUL 3: UI/Web Service
│       ├── README.md                       # Instrucțiuni lansare aplicație
│       └── main.py                         # Aplicație principală
│
├── models/
│   ├── untrained_model.h5                  # Model schelet neantrenat (Etapa 4)
│   ├── trained_model.h5                    # Model antrenat baseline (Etapa 5)
│   ├── optimized_model.h5                  # Model FINAL optimizat (Etapa 6) ← FOLOSIT
│   └── final_model.onnx                    # (opțional) Export ONNX pentru deployment
│
├── results/
│   ├── training_history.csv                # Istoric antrenare - toate epocile (Etapa 5)
│   ├── test_metrics.json                   # Metrici baseline test set (Etapa 5)
│   ├── optimization_experiments.csv        # Toate experimentele optimizare (Etapa 6)
│   ├── final_metrics.json                  # Metrici finale model optimizat (Etapa 6)
│   └── error_analysis.json                 # Analiza detaliată erori (Etapa 6)
│
├── config/
│   ├── preprocessing_params.pkl            # Parametri preprocesare salvați (Etapa 3)
│   └── optimized_config.yaml               # Configurație finală model (Etapa 6)
│
├── requirements.txt                        # Dependențe Python (actualizat la fiecare etapă)
└── .gitignore                              # Fișiere excluse din versionare
```

### Legendă Progresie pe Etape

| Folder / Fișier | Etapa 3 | Etapa 4 | Etapa 5 | Etapa 6 |
|-----------------|:-------:|:-------:|:-------:|:-------:|
| `data/raw/`, `processed/`, `train/`, `val/`, `test/` | ✓ Creat | - | Actualizat* | - |
| `data/generated/` | - | ✓ Creat | - | - |
| `src/preprocessing/` | ✓ Creat | - | Actualizat* | - |
| `src/data_acquisition/` | - | ✓ Creat | - | - |
| `src/neural_network/model.py` | - | ✓ Creat | - | - |
| `src/neural_network/train.py`, `evaluate.py` | - | - | ✓ Creat | - |
| `src/neural_network/optimize.py`, `visualize.py` | - | - | - | ✓ Creat |
| `src/app/` | - | ✓ Creat | Actualizat | Actualizat |
| `models/untrained_model.*` | - | ✓ Creat | - | - |
| `models/trained_model.*` | - | - | ✓ Creat | - |
| `models/optimized_model.*` | - | - | - | ✓ Creat |
| `docs/state_machine.*` | - | ✓ Creat | - | (v2 opțional) |
| `docs/etapa3_analiza_date.md` | ✓ Creat | - | - | - |
| `docs/etapa4_arhitectura_SIA.md` | - | ✓ Creat | - | - |
| `docs/etapa5_antrenare_model.md` | - | - | ✓ Creat | - |
| `docs/etapa6_optimizare_concluzii.md` | - | - | - | ✓ Creat |
| `docs/confusion_matrix_optimized.png` | - | - | - | ✓ Creat |
| `docs/screenshots/` | - | ✓ Creat | Actualizat | Actualizat |
| `results/training_history.csv` | - | - | ✓ Creat | - |
| `results/optimization_experiments.csv` | - | - | - | ✓ Creat |
| `results/final_metrics.json` | - | - | - | ✓ Creat |
| **README.md** (acest fișier) | Draft | Actualizat | Actualizat | **FINAL** |

*\* Actualizat dacă s-au adăugat date noi în Etapa 4*

### Convenție Tag-uri Git

| Tag | Etapa | Commit Message Recomandat |
|-----|-------|---------------------------|
| `v0.3-data-ready` | Etapa 3 | "Etapa 3 completă - Dataset analizat și preprocesat" |
| `v0.4-architecture` | Etapa 4 | "Etapa 4 completă - Arhitectură SIA funcțională" |
| `v0.5-model-trained` | Etapa 5 | "Etapa 5 completă - Accuracy=X.XX, F1=X.XX" |
| `v0.6-optimized-final` | Etapa 6 | "Etapa 6 completă - Accuracy=X.XX, F1=X.XX (optimizat)" |

---

## 9. Instrucțiuni de Instalare și Rulare

### 9.1 Cerințe Preliminare

```
Python >= 3.8 (recomandat 3.10+)
pip >= 21.0
[sau LabVIEW >= 2020 pentru proiecte LabVIEW]
```

### 9.2 Instalare

```bash
# 1. Clonare repository
git clone [URL_REPOSITORY]
cd proiect-rn-[nume-prenume]

# 2. Creare mediu virtual (recomandat)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# sau: venv\Scripts\activate    # Windows

# 3. Instalare dependențe
pip install -r requirements.txt
```

### 9.3 Rulare Pipeline Complet

```bash
# Pasul 1: Preprocesare date (dacă rulați de la zero)
python src/preprocessing/data_cleaner.py
python src/preprocessing/data_splitter.py --stratify --random_state 42

# Pasul 2: Antrenare model (pentru reproducere rezultate)
python src/neural_network/train.py --config config/optimized_config.yaml

# Pasul 3: Evaluare model pe test set
python src/neural_network/evaluate.py --model models/optimized_model.h5

# Pasul 4: Lansare aplicație UI
streamlit run src/app/main.py
# sau: python src/app/main.py (pentru Flask/FastAPI)
# sau: [instrucțiuni LabVIEW dacă aplicabil]
```

### 9.4 Verificare Rapidă 

```bash
# Verificare că modelul se încarcă corect
python -c "from src.neural_network.model import load_model; m = load_model('models/optimized_model.h5'); print('✓ Model încărcat cu succes')"

# Verificare inferență pe un exemplu
python src/neural_network/evaluate.py --model models/optimized_model.h5 --quick-test
```

### 9.5 Structură Comenzi LabVIEW (dacă aplicabil)

```
[Completați dacă proiectul folosește LabVIEW]
1. Deschideți [nume_proiect].lvproj
2. Rulați Main.vi
3. ...
```

---

## 10. Concluzii și Discuții

### 10.1 Evaluare Performanță vs Obiective Inițiale

## 10. Concluzii și Discuții

### 10.1 Evaluare Performanță vs Obiective Inițiale

| Obiectiv Definit (Secțiunea 2) | Target | Realizat | Status |
|--------------------------------|--------|----------|--------|
| Detectarea timpurie a situațiilor de risc la utilaje | Detectare corectă >90% cazuri | Detectare ~99% cazuri | ✓ |
| Reducerea intervențiilor neplanificate prin monitorizare automată | Reducere estimată >30% opriri | Sistemul poate identifica aproape toate situațiile de risc | ✓ |
| Accuracy pe test set | ≥70% | 99.33% | ✓ |
| F1-Score pe test set | ≥0.65 | 0.99 | ✓ |
| Latență inferență pentru aplicație | ≤50 ms | ~40 ms | ✓ |


### 10.2 Ce NU Funcționează – Limitări Cunoscute

1. **Limitare 1:** Datele folosite sunt generate prin simulare și nu provin încă dintr-o linie reală de producție, deci pot exista diferențe față de condițiile reale.

2. **Limitare 2:** Modelul poate genera uneori alerte false când apar variații scurte ale parametrilor, chiar dacă utilajul nu are o problemă reală.

3. **Limitare 3:** Modelul nu a fost testat încă pe tipuri complet noi de defecte, deci performanța poate scădea în situații necunoscute.

4. **Funcționalități planificate dar neimplementate:** Integrarea directă cu un sistem real de monitorizare industrială și rularea modelului pe echipamente edge dedicate.

---

### 10.3 Lecții Învățate (Top 5)

1. **Prelucrarea corectă a datelor este foarte importantă:** dacă datele nu sunt curate, modelul învață greșit indiferent de arhitectură.

2. **Un model mai simplu poate funcționa la fel de bine ca unul complex**, dar este mai rapid și mai ușor de întreținut.

3. **Analiza trendului în timp este mai utilă decât o singură predicție**, deoarece ajută la evitarea alarmelor false.

4. **Optimizarea parametrilor are impact mare asupra performanței**, chiar fără modificări majore ale rețelei.

5. **Testarea aplicației complete, nu doar a modelului**, este importantă pentru a vedea dacă soluția funcționează în practică.

### 10.4 Retrospectivă

**Ce ați schimba dacă ați reîncepe proiectul?**

*[1-2 paragrafe: Decizii pe care le-ați lua diferit, cu justificare bazată pe experiența acumulată]*

Dacă aș relua proiectul, aș începe mai devreme cu analiza datelor și cu structura aplicației, deoarece o parte din timp a fost consumată cu reorganizarea codului pe parcurs. De asemenea, aș încerca să integrez mai devreme partea de dashboard pentru a testa sistemul complet încă din etapele inițiale.

O altă schimbare ar fi testarea modelului pe scenarii mai variate încă din fazele de început, pentru a observa mai repede unde apar clasificări greșite și a putea ajusta datele sau modelul din timp.


### 10.5 Direcții de Dezvoltare Ulterioară

| Termen | Îmbunătățire Propusă | Beneficiu Estimat |
|--------|---------------------|-------------------|
| **Short-term** (1-2 săptămâni) | Generarea mai multor scenarii de defect pentru datele simulate | Detectare mai bună a cazurilor rare de defect |
| **Medium-term** (1-2 luni) | Testarea sistemului pe date reale colectate din producție | Creșterea stabilității modelului în situații reale |
| **Long-term** | Integrarea sistemului într-o infrastructură industrială reală și rularea pe dispozitive dedicate | Monitorizare în timp real și costuri mai mici de operare |

---

## 11. Bibliografie

*[Minimum 3 surse cu DOI/link funcțional - format: Autor, Titlu, Anul, Link]*

1. TensorFlow Team, *TensorFlow Documentation*, 2023.  
   URL: https://www.tensorflow.org/

2. Keras Team, *Keras Documentation*, 2023.  
   URL: https://keras.io/

3. Géron, A., *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, O'Reilly Media, 2019.  
   URL: https://www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/

4. Lee, J., et al., *Predictive Maintenance of Industrial Machines using Machine Learning*, 2014.  
   DOI: https://doi.org/10.1016/j.cirp.2014.03.055


**Exemple format:**
- Abaza, B., 2025. AI-Driven Dynamic Covariance for ROS 2 Mobile Robot Localization. Sensors, 25, 3026. https://doi.org/10.3390/s25103026
- Keras Documentation, 2024. Getting Started Guide. https://keras.io/getting_started/

---

## 12. Checklist Final (Auto-verificare înainte de predare)

### Cerințe Tehnice Obligatorii

- [✅] **Accuracy ≥70%** pe test set (verificat în `results/final_metrics.json`)
- [✅] **F1-Score ≥0.65** pe test set
- [✅] **Contribuție ≥40% date originale** (verificabil în `data/generated/`)
- [✅] **Model antrenat de la zero** (NU pre-trained fine-tuning)
- [✅] **Minimum 4 experimente** de optimizare documentate (tabel în Secțiunea 5.3)
- [✅] **Confusion matrix** generată și interpretată (Secțiunea 6.2)
- [✅] **State Machine** definit cu minimum 4-6 stări (Secțiunea 4.2)
- [✅] **Cele 3 module funcționale:** Data Logging, RN, UI (Secțiunea 4.1)
- [✅] **Demonstrație end-to-end** disponibilă în `docs/demo/`

### Repository și Documentație

- [✅] **README.md** complet (toate secțiunile completate cu date reale)
- [✅] **4 README-uri etape** prezente în `docs/` (etapa3, etapa4, etapa5, etapa6)
- [✅] **Screenshots** prezente în `docs/screenshots/`
- [✅] **Structura repository** conformă cu Secțiunea 8
- [✅] **requirements.txt** actualizat și funcțional
- [✅] **Cod comentat** (minim 15% linii comentarii relevante)
- [✅] **Toate path-urile relative** (nu absolute: `/Users/...` sau `C:\...`)

### Acces și Versionare

- [✅] **Repository accesibil** cadrelor didactice RN (public sau privat cu acces)
- [✅] **Tag `v0.6-optimized-final`** creat și pushed
- [ ] **Commit-uri incrementale** vizibile în `git log` (nu 1 commit gigantic)
- [ ] **Fișiere mari** (>100MB) excluse sau în `.gitignore`

### Verificare Anti-Plagiat

- [✅] Model antrenat **de la zero** (weights inițializate random, nu descărcate)
- [✅] **Minimum 40% date originale** (nu doar subset din dataset public)
- [✅] Cod propriu sau clar atribuit (surse citate în Bibliografie)

---

## Note Finale

**Versiune document:** FINAL pentru examen  
**Ultima actualizare:** [02/12/2026]  
**Tag Git:** `v0.6-optimized-final`

---

*Acest README servește ca documentație principală pentru Livrabilul 1 (Aplicație RN). Pentru Livrabilul 2 (Prezentare PowerPoint), consultați structura din RN_Specificatii_proiect.pdf.*
# Proiect Predictive Maintenance

Structură generată automat.
