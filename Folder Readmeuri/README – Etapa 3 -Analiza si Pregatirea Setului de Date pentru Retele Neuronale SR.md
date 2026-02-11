# 📘 README – Etapa 3: Analiza și Pregătirea Setului de Date pentru Rețele Neuronale

**Disciplina:** Rețele Neuronale  
**Instituție:** POLITEHNICA București – FIIR  
**Student:** Stupu Rares-Andrei
**Data:** [20.11.2025]  

---

## Introducere

Acest document descrie activitățile realizate în **Etapa 3**, în care se analizează și se preprocesează setul de date necesar proiectului „Rețele Neuronale". Scopul etapei este pregătirea corectă a datelor pentru instruirea modelului RN, respectând bunele practici privind calitatea, consistența și reproductibilitatea datelor.

---

##  1. Structura Repository-ului Github (versiunea Etapei 3)

```
project-name/
├── README.md
├── docs/
│   └── datasets/          # descriere seturi de date, surse, diagrame
├── data/
│   ├── raw/               # date brute
│   ├── processed/         # date curățate și transformate
│   ├── train/             # set de instruire
│   ├── validation/        # set de validare
│   └── test/              # set de testare
├── src/
│   ├── preprocessing/     # funcții pentru preprocesare
│   ├── data_acquisition/  # generare / achiziție date (dacă există)
│   └── neural_network/    # implementarea RN (în etapa următoare)
├── config/                # fișiere de configurare
└── requirements.txt       # dependențe Python (dacă aplicabil)
```

---

##  2. Descrierea Setului de Date

### 2.1 Sursa datelor

* **Origine:** Datele provin dintr-o simulare programatică a comportamentului fizic al unui motor electric industrial. Aceasta include modelarea temperaturii, vibrațiilor și turației în funcție de sarcină și de gradul de uzură al componentelor
* **Modul de achiziție:** ☐ Senzori reali / x Simulare / ☐ Fișier extern / x Generare programatică
* **Perioada / condițiile colectării:** Ianuarie 2026. Datele au fost generate într-un mediu virtual controlat, simulând 500 de ore de funcționare continuă, incluzând perioade de stres mecanic și scenarii de defectare progresivă.

### 2.2 Caracteristicile dataset-ului

* **Număr total de observații:** 86292
* **Număr de caracteristici (features):** 12
* **Tipuri de date:** x Numerice / x Categoriale / x Temporale / ☐ Imagini
* **Format fișiere:** x CSV / ☐ TXT / ☐ JSON / ☐ PNG / ☐ Altele: [...]

### 2.3 Descrierea fiecărei caracteristici

| **Caracteristică** | **Tip**    | **Unitate** |**Descriere**                                          | **Domeniu valori** |
| ------------------ | ---------- | ----------- | ------------------------------------------------------ | ------------------ |
| timestamp          | temporal   | –           | Momentul înregistrării măsurătorii                     | datetime           |
| machine_id         | categorial | –           | Identificator unic al echipamentului                   | {M01, M02, M03, …} |
| temperature_mean   | numeric    | °C          | Media temperaturii pe fereastră temporală              | 20 – 120           |
| temperature_std    | numeric    | °C          | Deviația standard a temperaturii pe fereastră          | 0 – 15             |
| vibration_mean     | numeric    | a.u.        | Media vibrațiilor pe fereastră temporală               | 0 – 10             |
| vibration_std      | numeric    | a.u.        | Deviația standard a vibrațiilor                        | 0 – 5              |
| rotations_mean     | numeric    | rpm         | Media rotațiilor pe fereastră temporală                | 500 – 3000         |
| rotations_std      | numeric    | rpm         | Deviația standard a rotațiilor pe fereastră            | 0 – 800            |
| temperature_diff   | numeric    | °C          | Diferența temperaturii față de valoarea anterioară     | -10 – 10           |
| vibration_diff     | numeric    | a.u.        | Diferența vibrațiilor față de valoarea anterioară      | -2 – 2             |
| rotations_diff     | numeric    | rpm         | Diferența rotațiilor față de valoarea anterioară       | -500 – 500         |
| label              | categorial | –           | Starea echipamentului (0-normal, 1-warning, 2-failure) | {0, 1, 2}          |


**Fișier recomandat:**  `data/README.md`

---

##  3. Analiza Exploratorie a Datelor (EDA) – Sintetic

### 3.1 Statistici descriptive aplicate

* Pentru caracteristicile numerice din setul de date au fost calculate statistici descriptive de bază, incluzând media, mediana și deviația standard, pentru a evalua tendința centrală și dispersia valorilor.
De asemenea, au fost determinate valorile minime și maxime, precum și quartilele (Q1 și Q3), oferind o imagine completă asupra distribuției fiecărei variabile.

* Distribuțiile caracteristicilor au fost analizate prin histograme, evidențiind comportamentul tipic al variabilelor în regim normal de funcționare, precum și apariția unor valori extreme.

* Identificarea outlierilor a fost realizată utilizând metoda IQR (Interquartile Range). Outlierii identificați sunt considerați evenimente rare, specifice contextului industrial (ex. suprasarcină, vibrații ridicate), și nu au fost eliminați automat, întrucât pot conține informație relevantă pentru predicția defectelor.

### 3.2 Analiza calității datelor

* Analiza valorilor lipsă a indicat faptul că nu există valori lipsă în setul de date, procentul de missing values fiind 0% pentru toate coloanele, ceea ce confirmă o calitate ridicată a datelor colectate.

* Nu au fost identificate valori inconsistente sau eronate din punct de vedere fizic; intervalele de variație ale caracteristicilor sunt conforme cu așteptările pentru un sistem industrial real.

* Analiza corelațiilor între caracteristicile numerice a evidențiat corelații puternice între temperatură, vibrații și starea latentă de sănătate, precum și corelații reduse între alte variabile (ex. turație), indicând faptul că setul de date nu conține caracteristici complet redundante și că fiecare variabilă contribuie cu informație relevantă.

### 3.3 Probleme identificate
* Nu au fost identificate valori lipsă în setul de date.
* Distribuțiile unor caracteristici sunt neuniforme, cu prezența unor valori extreme, specifice evenimentelor rare din mediul   industrial.
* Existența unui posibil dezechilibru de clase (stare normală mult mai frecventă decât stări de avertizare sau defect), situație tipică în aplicațiile de mentenanță predictivă, care necesită atenție în etapa de antrenare a rețelei neuronale.

##  4. Preprocesarea Datelor

### 4.1 Curățarea datelor

* **Eliminarea duplicatelor:** au fost eliminate înregistrările duplicate (dacă au existat), pentru a evita influențarea statisticilor și a modelului.

* **Tratarea valorilor** lipsă: în urma analizei EDA, setul de date nu conține valori lipsă (0% missing values pe toate coloanele), astfel că nu a fost necesară imputarea sau eliminarea de rânduri.

* **Tratarea outlierilor:** outlierii au fost identificați prin metoda IQR. Aceștia nu au fost eliminați automat, deoarece în context industrial pot reprezenta evenimente rare relevante (suprasarcină, vibrații ridicate). Modelul este lăsat să învețe aceste situații din date.

### 4.2 Transformarea caracteristicilor
* **Normalizare / Standardizare:** Datele numerice au fost normalizate utilizând o metodă de standardizare, astfel încât toate caracteristicile să aibă medie zero și deviație standard unitară. Parametrii de normalizare sunt calculați exclusiv pe setul de antrenare și reutilizați ulterior pentru seturile de validare și test, pentru a evita scurgerea de informație (data leakage)

* **Encoding pentru variabile categoriale:** variabila machine_id nu este utilizată ca intrare directă în rețea (este folosită pentru filtrare/analiză și pentru dashboard). Ieșirea rețelei neuronale este un scor de risc continuu, cu valori între 0 și 1. Acest scor este ulterior interpretat printr-un strat decizional bazat pe praguri, pentru a defini niveluri de risc (normal, avertizare, critic). Modelul nu realizează clasificare directă, ci estimează gradul de risc, oferind o reprezentare mai fină a stării sistemului.

*  **Ajustarea dezechilibrului de clasă:** dataset-ul poate fi dezechilibrat (normal >> warning/failure). Dacă este necesar, dezechilibrul este tratat în etapa de antrenare prin ponderi de clasă sau prin praguri de decizie, fără a modifica artificial datele brute. Dezechilibrul claselor este specific aplicațiilor de mentenanță predictivă, deoarece stările de avarie sunt rare comparativ cu funcționarea normală.

### 4.3 Structurarea seturilor de date

**Împărțire recomandată:**
* 70% – train
* 15% – validation
* 15% – test

**Principii respectate:**
* Stratificare pentru clasificare
* Fără scurgere de informație (data leakage)
* Statistici calculate DOAR pe train și aplicate pe celelalte seturi

### 4.4 Salvarea rezultatelor preprocesării

* Datele procesate sunt salvate în: 
`data/processed/features.csv`

* Seturile train/validation/test sunt salvate în:
`data/train/`
`data/validation/`
`data/test/`

* Parametrii de preprocesare (scaler și setări) sunt salvați în:

`config/preprocessing_params.pkl`

* Informațiile despre split sunt salvate în:

`config/split_info.json`

---

##  5. Fișiere Generate în Această Etapă

* `data/raw/` – date brute
* `data/processed/` – date curățate & transformate
* `data/train/`, `data/validation/`, `data/test/` – seturi finale
* `src/preprocessing/` – codul de preprocesare
* `data/README.md` – descrierea dataset-ului

---

##  6. Stare Etapă (de completat de student)

- [✅] Structură repository configurată
- [✅] Dataset analizat (EDA realizată)
- [✅] Date preprocesate
- [✅] Seturi train/val/test generate
- [✅] Documentație actualizată în README + `data/README.md`

---
