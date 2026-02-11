# 📘 README – Etapa 4: Arhitectura Completă a Aplicației SIA bazată pe Rețele Neuronale

**Disciplina:** Rețele Neuronale  
**Instituție:** POLITEHNICA București – FIIR  
**Student:** Stupu Rares-Andrei 
**Link Repository GitHub**https://github.com/StupuRares/Predictive-Maintenance
**Data:** [04.12.2025]  
---

## Scopul Etapei 4

Această etapă corespunde punctului **5. Dezvoltarea arhitecturii aplicației software bazată pe RN** din lista de 9 etape - slide 2 **RN Specificatii proiect.pdf**.

**Trebuie să livrați un SCHELET COMPLET și FUNCȚIONAL al întregului Sistem cu Inteligență Artificială (SIA). In acest stadiu modelul RN este doar definit și compilat (fără antrenare serioasă).**

### IMPORTANT - Ce înseamnă "schelet funcțional":

 **CE TREBUIE SĂ FUNCȚIONEZE:**
- Toate modulele pornesc fără erori
- Pipeline-ul complet rulează end-to-end (de la date → până la output UI)
- Modelul RN este definit și compilat (arhitectura există)
- Web Service/UI primește input și returnează output

 **CE NU E NECESAR ÎN ETAPA 4:**
- Model RN antrenat cu performanță bună
- Hiperparametri optimizați
- Acuratețe mare pe test set
- Web Service/UI cu funcționalități avansate

**Scopul anti-plagiat:** Nu puteți copia un notebook + model pre-antrenat de pe internet, pentru că modelul vostru este NEANTRENAT în această etapă. Demonstrați că înțelegeți arhitectura și că ați construit sistemul de la zero.

---

##  Livrabile Obligatorii

### 1. Tabelul Nevoie Reală → Soluție SIA → Modul Software (max ½ pagină)
Completați in acest readme tabelul următor cu **minimum 2-3 rânduri** care leagă nevoia identificată în Etapa 1-2 cu modulele software pe care le construiți (metrici măsurabile obligatoriu):

|| **Nevoie reală concretă** | **Cum o rezolvă SIA-ul vostru** | **Modul software responsabil** |
|---------------------------|----------------------------------|--------------------------------|
| Detectarea degradării rulmenților/lagărelor pe utilaje rotative (vibrații + temperatură + rotații) înainte de avarie | Clasificare în 3 stări (NORMAL / WARNING / FAILURE_SOON) + estimare probabilități; output în UI pentru suport decizie operator | Data Logging/Acquisition + RN Module + UI |
| Reducerea opririlor neplanificate prin recomandare de acțiune (inspecție vs oprire planificată) | Transform probabilitățile modelului într-un **risk score** (0–1) și un **decision layer**: NORMAL_OPERATION / SCHEDULE_INSPECTION / PLAN_STOP | RN Module + UI |
| Monitorizarea evoluției riscului (trend) pentru a detecta degradare accelerată | Calculez panta riscului (risk_slope) pe fereastră glisantă și semnalizez „ACCELERATING_RISK” dacă trendul crește rapid | RN Module + UI |

Metrici măsurabile (pentru demo):
- Pipeline end-to-end rulează fără erori: generare → preprocesare → inferență → UI
- Output UI: risc + acțiune recomandată + alertă trend (vizibil pe dashboard)
- Latența inferenței este suficient de mică pentru rulare locală (CPU) în demo (Streamlit)

**Instrucțiuni:**
- Fiți concreti (nu vagi): "detectare fisuri sudură" ✓, "îmbunătățire proces" ✗
- Specificați metrici măsurabile: "< 2 secunde", "> 95% acuratețe", "reducere 20%"
- Legați fiecare nevoie de modulele software pe care le dezvoltați

---

### 2. Contribuția Voastră Originală la Setul de Date – MINIM 40% din Totalul Observațiilor Finale

**Regula generală:** Din totalul de **N observații finale** în `data/processed/`, **minimum 40%** trebuie să fie **contribuția voastră originală**.

### Contribuția originală la setul de date:

**Total observații finale:** 86,290 (după Etapa 3 + Etapa 4)  
**Observații originale:** 86,290 (100%)

**Tipul contribuției:**
[X] Date generate prin simulare fizică  
[ ] Date achiziționate cu senzori proprii  
[ ] Etichetare/adnotare manuală  
[ ] Date sintetice prin metode avansate  

**Descriere detaliată:**
Dataset-ul este generat programatic pentru a simula funcționarea unor echipamente industriale rotative (ex: motoare/lagăre/ventilatoare industriale). Pentru fiecare `machine_id`, se simulează evoluția în timp a variabilelor de proces relevante: temperatură, vibrații și rotații (rpm), împreună cu o variabilă de sarcină (load). Etichetarea (NORMAL/WARNING/FAILURE_SOON) este derivată din reguli fizic-intuitive: creșterea temperaturii și vibrațiilor + degradarea în timp conduc la trecerea în stări de avertizare și apoi avarie iminentă.

Scopul generării este să existe o componentă originală clară și verificabilă, fără a depinde de dataset-uri publice, dar păstrând un comportament realist: zgomot de senzor, trenduri lente, episoade de creștere și tranziții între stări.

**Locația codului:** `src/data_acquisition/generate_machine_logs.py`  
**Locația datelor:** `data/generated/machine_logs.csv`  

**Dovezi (minim în repo):**
- Fișier date originale: `data/generated/machine_logs.csv`
- Config split + număr observații: `config/split_info.json`


#### Exemple pentru "contribuție originală":
-Simulări fizice realiste cu ecuații și parametri justificați  
-Date reale achiziționate cu senzori proprii (setup documentat)  
-Augmentări avansate cu justificare fizică (ex: simulare perspective camera industrială)  


#### Atenție - Ce NU este considerat "contribuție originală":

- Augmentări simple (rotații, flips, crop) pe date publice  
- Aplicare filtre standard (Gaussian blur, contrast) pe imagini publice  
- Normalizare/standardizare (aceasta e preprocesare, nu generare)  
- Subset dintr-un dataset public (ex: selectat 40% din ImageNet)


---

### 3. Diagrama State Machine a Întregului Sistem (OBLIGATORIE)

**Cerințe:**
- **Minimum 4-6 stări clare** cu tranziții între ele
- **Formate acceptate:** PNG/SVG, pptx, draw.io 
- **Locație:** `docs/state_machine.png`
- **Legendă obligatorie:** 1-2 paragrafe în acest README: "De ce ați ales acest State Machine pentru nevoia voastră?"

**Locație:** `docs/state_machine.png`

State Machine propus (monitorizare + inferență + afișare):

IDLE → ACQUIRE_DATA → PREPROCESS → INFERENCE → DECISION → DISPLAY_UI → LOG_RESULTS → (loop la ACQUIRE_DATA)
                                      │
                                      └────────────→ ERROR → SAFE_STOP → STOP

#### Justificarea State Machine-ului ales:

Am ales arhitectura de tip **monitorizare continuă** deoarece nevoia reală este mentenanța predictivă pentru utilaje industriale: avem flux repetitiv (date → preprocesare → inferență → afișare), nu o singură predicție izolată.

Stările principale sunt:
1. **IDLE**: sistemul este pornit, așteaptă inițializarea resurselor.
2. **ACQUIRE_DATA**: se încarcă/generază datele brute (CSV) pentru una sau mai multe mașini.
3. **PREPROCESS**: se calculează features pe ferestre (ex: medii mobile / trend / deviații) și se aplică scaler-ul salvat.
4. **INFERENCE**: se rulează modelul RN (în Etapa 4 poate fi neantrenat; este definit și compilat).
5. **DECISION**: se transformă probabilitățile în risk score și acțiune recomandată (layer determinist).
6. **DISPLAY_UI**: se afișează output în dashboard (risk, acțiune, trend).
7. **LOG_RESULTS**: se salvează rezultatele (ex: `results/risk_timeline.csv`) pentru audit/istoric.

Starea **ERROR** este necesară deoarece în aplicații industriale pot apărea erori de fișier (CSV lipsă), date corupte, incompatibilitate de coloane/feature-uri sau model indisponibil. În acest caz sistemul trece în **SAFE_STOP** pentru a preveni afișarea unor rezultate incorecte.


---

**Notă pentru proiecte simple:**
Chiar dacă aplicația voastră este o clasificare simplă (user upload → classify → display), trebuie să modelați fluxul ca un State Machine. Acest exercițiu vă învață să gândiți modular și să anticipați toate stările posibile (inclusiv erori).



### 4. Scheletul Complet al celor 3 Module Cerute la Curs (slide 7)

Toate cele 3 module trebuie să **pornească și să ruleze fără erori** la predare. Nu trebuie să fie perfecte, dar trebuie să demonstreze că înțelegeți arhitectura.

| **Modul** | **Implementare în proiect** | **Cerință minimă funcțională (la predare)** |
|-----------|------------------------------|----------------------------------------------|
| **1. Data Logging / Acquisition** | `src/data_acquisition/generate_machine_logs.py` + `data/generated/machine_logs.csv` | Generează CSV cu date originale (minim 100 samples) fără erori |
| **2. Neural Network Module** | `src/neural_network/model.py` + `src/neural_network/save_untrained.py` + `models/untrained_model.h5` | Model RN definit + compilat, poate fi salvat și reîncărcat (neantrenat) |
| **3. Web Service / UI** | `src/app/dashboard.py` (Streamlit) | UI pornește fără erori, primește input (select machine + interval) și afișează output |


#### Detalii per modul:

#### **Modul 1: Data Logging / Acquisition**

**Funcționalități obligatorii:**
- [✅] Cod rulează fără erori: `python -m src.data_acquisition.generate_machine_logs` 
- [✅] Generează CSV în format compatibil cu preprocesarea din Etapa 3
- [✅] Include minimum 40% date originale în dataset-ul final
- [✅] Documentație în cod: ce date generează, cu ce parametri

#### **Modul 2: Neural Network Module**

**Funcționalități obligatorii:**
- [✅] Arhitectură RN definită și compilată fără erori
- [✅] Model poate fi salvat și reîncărcat
- [✅] Include justificare pentru arhitectura aleasă (în docstring sau README)
- [✅] **NU trebuie antrenat** cu performanță bună (weights pot fi random)


#### **Modul 3: Web Service / UI**

**Funcționalități MINIME obligatorii:**
- [✅] Propunere Interfață ce primește input de la user (formular, file upload, sau API endpoint)
- [✅] Includeți un screenshot demonstrativ în `docs/screenshots/`

**Ce NU e necesar în Etapa 4:**
- UI frumos/profesionist cu grafică avansată
- Funcționalități multiple (istorice, comparații, statistici)
- Predicții corecte (modelul e neantrenat, e normal să fie incorect)
- Deployment în cloud sau server de producție

**Scop:** Prima demonstrație că pipeline-ul end-to-end funcționează: input user → preprocess → model → output.


## Structura Repository-ului la Finalul Etapei 4 (OBLIGATORIE)

**Verificare consistență cu Etapa 3:**

```
proiect-rn-[nume-prenume]/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── generated/  # Date originale
│   ├── train/
│   ├── validation/
│   └── test/
├── src/
│   ├── data_acquisition/
│   ├── preprocessing/  # Din Etapa 3
│   ├── neural_network/
│   └── app/  # UI schelet
├── docs/
│   ├── state_machine.*           #(state_machine.png sau state_machine.pptx sau state_machine.drawio)
│   └── [alte dovezi]
├── models/  # Untrained model
├── config/
├── README.md
├── README_Etapa3.md              # (deja existent)
├── README_Etapa4_Arhitectura_SIA.md              # ← acest fișier completat (în rădăcină)
└── requirements.txt  # Sau .lvproj
```

**Diferențe față de Etapa 3:**
- Adăugat `data/generated/` pentru contribuția dvs originală
- Adăugat `src/data_acquisition/` - MODUL 1
- Adăugat `src/neural_network/` - MODUL 2
- Adăugat `src/app/` - MODUL 3
- Adăugat `models/` pentru model neantrenat
- Adăugat `docs/state_machine.png` - OBLIGATORIU
- Adăugat `docs/screenshots/` pentru demonstrație UI

---

## Checklist Final – Bifați Totul Înainte de Predare

### Documentație și Structură
- [✅] Tabelul Nevoie → Soluție → Modul complet (minimum 2 rânduri cu exemple concrete completate in README_Etapa4_Arhitectura_SIA.md)
- [✅] Declarație contribuție 40% date originale completată în README_Etapa4_Arhitectura_SIA.md
- [✅] Cod generare/achiziție date funcțional și documentat
- [✅] Dovezi contribuție originală: grafice + log + statistici în `docs/`
- [✅] Diagrama State Machine creată și salvată în `docs/state_machine.*`
- [✅] Legendă State Machine scrisă în README_Etapa4_Arhitectura_SIA.md (minimum 1-2 paragrafe cu justificare)
- [✅] Repository structurat conform modelului de mai sus (verificat consistență cu Etapa 3)

### Modul 1: Data Logging / Acquisition
- [✅] Cod rulează fără erori `src.data_acquisition.generate_machine_logs`
- [✅] Produce minimum 40% date originale din dataset-ul final
- [✅] CSV generat în format compatibil cu preprocesarea din Etapa 3
- [✅] Documentație în `src/data_acquisition/README.md` cu:
  - [✅] Metodă de generare/achiziție explicată
  - [✅] Parametri folosiți (frecvență, durată, zgomot, etc.)
  - [✅] Justificare relevanță date pentru problema voastră
- [✅] Fișiere în `data/generated/` conform structurii

### Modul 2: Neural Network
- [✅] Arhitectură RN definită și documentată în cod (docstring detaliat) - versiunea inițială 
- [✅] README în `src/neural_network/` cu detalii arhitectură curentă

### Modul 3: Web Service / UI
- [✅] Propunere Interfață ce pornește fără erori (comanda de lansare testată)
- [✅] Screenshot demonstrativ în `docs/screenshots/ui_demo.png`
- [✅] README în `src/app/` cu instrucțiuni lansare (comenzi exacte)

---

**Predarea se face prin commit pe GitHub cu mesajul:**  
`"Etapa 4 completă - Arhitectură SIA funcțională"`

**Tag obligatoriu:**  
`git tag -a v0.4-architecture -m "Etapa 4 - Skeleton complet SIA"`


