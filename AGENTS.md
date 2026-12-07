# AGENTS.md — Instrucțiuni de Proiect (TIA 2026)

## 1. Obiectiv și Context
Acest repository implementează un proiect de reproducere și extindere a articolului **Grinsztajn et al. (NeurIPS 2022)**, *"Why do tree-based models still outperform deep learning on typical tabular data?"*:
1. **Reproducere OpenML:** Evaluarea modelelor pe 5 seturi de date numerice de clasificare binară, incluzând testele de stres (caracteristici neinformative cu zgomot Gaussian și invarianța la rotație ortogonală).
2. **Extindere tabulară modernă:** Includerea modelului pre-antrenat **TabPFN** în același benchmark.
3. **Studiu de caz Control Tabular (Flappy Bird):** Colectare de date prin Behavioral Cloning de la un agent euristic expert, analiză de pruning pentru Decision Tree (curba Pareto dimensiune vs. scor live), evaluare offline vs. live și teste de stres aplicate în mediul de joc.

## 2. Constrângeri Hardware și Metodologice (CRITIC)
- **Hardware țintă:** NVIDIA RTX 4060 Laptop (8GB VRAM, CUDA activat).
- **Gestionarea memoriei:** Eliberează explicit memoria GPU (`torch.cuda.empty_cache()`) între antrenările MLP și inferențele TabPFN pentru a evita erorile OOM pe 8GB VRAM.
- **Protocolul de Hiperparametri (Diferență metodologică asumată):**
  - Spre deosebire de protocolul original Grinsztajn et al. (2022), care folosește căutare extensivă de hiperparametri (*random search*), acest proiect utilizează **hiperparametri ficși** definiți centralizat în `config.py`, combinați cu **early stopping** pe setul de validare (și optimizarea `ccp_alpha` pe validare pentru Decision Tree).
  - Această alegere este motivată de constrângerile hardware (8GB VRAM) și va fi analizată explicit ca limitare metodologică în raportul final.
  - **Cerință pentru cod:** Exportă automat configurația exactă de hiperparametri și timpii de antrenare în `results/tables/experiment_metadata.json` pentru trasabilitate completă și comparație transparentă cu lucrarea originală.

## 3. Reguli Stricte pentru Agenții AI
1. **Fără Data Leakage:** Imputarea valorilor lipsă, scalarea (`StandardScaler`) și selecția parametrilor de pruning/early stopping se fac **exclusiv** pe `X_train` / `X_val`, niciodată pe `X_test`.
2. **Reproductibilitate Totală:** Folosește o funcție comună `set_all_seeds(seed)` care fixează `random`, `numpy`, `torch`, `torch.cuda` și `os.environ["PYTHONHASHSEED"]`. Seed-urile oficiale sunt `[42, 43, 44, 45, 46]`.
3. **Mod Rapid de Test (`--smoke`):** Toate scripturile principale (`run_openml.py`, `run_flappy.py`) trebuie să suporte argumentul CLI `--smoke` (1 dataset, 1 seed, epoci/episoade reduse) pentru verificarea cap-coadă pe CUDA în sub 60 de secunde înainte de rularea completă.
4. **Salvare Intermediară (Checkpointing):** Salvează rezultatele în CSV/JSON după fiecare dataset/model, astfel încât o eroare neașteptată să nu piardă rulările deja finalizate.
5. **Zero Date Fabricate:** Tabelele `.tex` și graficele `.pdf` din `visualize.py` trebuie generate exclusiv din fișierele salvate în `results/tables/`.
6. **Cod Curat și Explicabil:** Folosește type hints, docstrings scurte și comentarii clare acolo unde logica nu este trivială (ex. sub-sampling TabPFN, alinierea transformărilor de rotație în bucla live Flappy Bird).
7. **Igienă Git:** Nu comite fișiere mari temporare, medii virtuale sau cache-uri OpenML.

## 4. Structura Proiectului
```text
Deep-Learning-outmatched/
├── AGENTS.md                  # Acest fișier de instrucțiuni
├── LICENSE                    # Licență MIT
├── README.md                  # Documentație, metodologie și rezultate finale
├── .gitignore                 # Exclude .venv/, __pycache__/, .idea/, openml_cache/, *.pt, *.pkl
├── requirements.txt           # Dependințe Python (cu suport CUDA)
├── config.py                  # Seed-uri, căi, hiperparametri ficși, setări OpenML & Flappy Bird
├── src/
│   ├── __init__.py
│   ├── utils.py               # set_all_seeds(), logging, salvare JSON/CSV, management CUDA
│   ├── data_openml.py         # Descărcare OpenML, curățare, split 70/15/15, sub-sampling (max 10k)
│   ├── models.py              # Interfață uniformă: DT (Pruned), XGBoost, MLP (PyTorch), TabPFN
│   ├── stress_tests.py        # Zgomot Gaussian și rotație ortogonală (aplicabile și pe OpenML și live)
│   ├── run_openml.py          # Benchmark OpenML + teste de stres + statistici pentru comparație cu Grinsztajn
│   ├── flappy_collect.py      # Verificare spațiu observații + agent expert (>100 țevi) + colectare 15k cadre
│   ├── run_flappy.py          # Antrenare, curbă pruning DT, evaluare offline vs. live + teste de stres
│   └── visualize.py           # Generare grafice vectoriale (.pdf/.png, 300 dpi) și tabele LaTeX (booktabs)
└── results/
    ├── tables/                # .csv, .json și .tex generate automat
    └── figures/               # stress_tests.{pdf,png}, flappy_pareto.{pdf,png}
```

## 5. Etapele de Implementare (Checklist Secvențial)
Implementează proiectul **strict pe etape**. După fiecare etapă, rulează verificarea aferentă înainte de a trece la următoarea și pregătește codul pentru un commit Git curat.

### Etapa 1: Mediu de lucru, Git și Configurație
- [x] Creează `.gitignore`, `requirements.txt`, `config.py` și `src/utils.py`.
- [x] Include în `requirements.txt`: `numpy`, `pandas`, `scikit-learn`, `scipy`, `openml`, `xgboost`, `torch`, `tabpfn`, `gymnasium`, `flappy-bird-gymnasium`, `matplotlib`, `seaborn`, `tqdm`.
- [x] Centralizează în `config.py`: `SEEDS = [42, 43, 44, 45, 46]`, căile de output, hiperparametrii ficși pentru toate cele 4 modele și lista seturilor OpenML.
- [x] **Verificare:** Rulează un scurt check în terminal care confirmă `torch.cuda.is_available() == True` (RTX 4060 detectat) și `xgboost` cu `device="cuda"`.

### Etapa 2: Datele OpenML și Interfața Modelelor (`data_openml.py`, `models.py`)
- [x] **Date (`src/data_openml.py`):**
  - Încarcă cele 5 seturi de clasificare binară numerică din benchmark-ul Grinsztajn et al. (OpenML suite `337` — *Numerical Classification*): `electricity`, `california`, `credit`, `bank-marketing`, `eye_movements`.
  - Loghează explicit `openml_data_id`, dimensiunea inițială și dimensiunea după curățare în metadata.
  - Elimină coloanele non-numerice; tratează `NaN` prin imputare cu mediana calculată exclusiv pe `X_train` (sau elimină rânduri dacă proporția e neglijabilă, documentat clar).
  - Codifică eticheta $y \in \{0, 1\}$.
  - Dacă numărul de instanțe $> 10{,}000$, aplică sub-sampling stratificat la exact $10{,}000$ de instanțe per seed.
  - Împarte stratificat: $70\%$ train / $15\%$ val / $15\%$ test.
  - `StandardScaler` se antrenează (`fit`) exclusiv pe `X_train` și se aplică doar unde este necesar (MLP, respectiv înainte de rotație).
- [x] **Modele (`src/models.py`):** Interfață comună (`fit(X_train, y_train, X_val, y_val)`, `predict(X_test)`, `predict_proba(X_test)`):
  - **Decision Tree (Pruned):** `DecisionTreeClassifier`, calculează `cost_complexity_pruning_path` pe train și alege `ccp_alpha` optim pe validare. Expune `node_count`.
  - **XGBoost:** `XGBClassifier(tree_method="hist", device="cuda", early_stopping_rounds=20)` cu evaluare pe `X_val`.
  - **MLP (PyTorch pe CUDA):** 3 straturi ascunse `[256, 128, 64]`, `ReLU`, `BatchNorm1d`, `Dropout(0.1)`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `BCEWithLogitsLoss`, `batch_size=128`, max 100 epoci cu *early stopping* pe `X_val`.
  - **TabPFN:** `TabPFNClassifier(device="cuda")`. Detectează dinamic limita maximă de instanțe suportată de versiunea instalată; dacă `len(X_train)` o depășește, aplică sub-sampling stratificat pe `X_train` și loghează explicit numărul real de instanțe folosite.
- [x] **Verificare:** Rulează un test unitar rapid pe 1 dataset și 1 seed pentru toate cele 4 modele.

### Etapa 3: Benchmark OpenML și Teste de Stres (`stress_tests.py`, `run_openml.py`)
- [x] **Teste de stres (`src/stress_tests.py`):**
  - **Testul 1 (Caracteristici neinformative):** Pentru $p \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$, adaugă $\lceil p \cdot d \rceil$ coloane cu zgomot Gaussian $\mathcal{N}(0, 1)$ (unde $d$ este numărul inițial de caracteristici).
  - **Testul 2 (Invarianța la rotație):** Generează matricea ortogonală $R \in \mathbb{R}^{d \times d}$ cu `scipy.stats.ortho_group.rvs(dim=d, random_state=seed)` și aplică $X' = X_{\text{scaled}} \cdot R$ pe train, val și test folosind aceeași matrice $R$ și același scaler antrenat pe train.
- [x] **Benchmark (`src/run_openml.py`):**
  - Rulează Baseline (Accuracy și ROC-AUC), Testul 1 și Testul 2 pe toate cele 5 dataset-uri și 5 seed-uri.
  - Calculează și salvează media $\pm$ deviația standard, degradarea relativă a acurateței la zgomot/rotație și clasamentul modelelor (pentru comparația directă cu concluziile din Grinsztajn et al., 2022).
- [x] **Verificare:** Rulează întâi `python -m src.run_openml --smoke`, apoi rularea completă și verifică rezumatul în consolă.

### Etapa 4: Studiul de Caz Flappy Bird (`flappy_collect.py`, `run_flappy.py`)
- [x] **Colectare (`src/flappy_collect.py`):**
  - Folosește `gymnasium.make("FlappyBird-v0", use_lidar=False)`.
  - **Pas obligatoriu de verificare:** Inspectează programatic forma și semnificația celor 12 caracteristici ale observației înainte de a scrie regula euristică (nu ghici indicii).
  - Implementează un agent expert euristic care trece constant de $> 100$ țevi pe 10 episoade de test.
  - Colectează $15{,}000$ de perechi $(s_t, a_t)$ (cu o mică rată controlată de zgomot/explorare pentru acoperirea stărilor de recuperare) și salvează în `results/flappy_dataset.csv`. Loghează distribuția claselor (flap vs. no-flap).
- [x] **Antrenare, Pruning și Evaluare (`src/run_flappy.py`):**
  - Split $70/15/15$. Antrenează DT (Unpruned), DT (Pruned pentru 5–6 niveluri de complexitate/`ccp_alpha` pentru curba Pareto), XGBoost și MLP.
  - **Evaluare offline:** Raportează atât Accuracy, cât și Macro-F1 / Balanced Accuracy (dat fiind dezechilibrul de clase).
  - **Evaluare live:** Rulează fiecare model timp de 50 de episoade cu seed-uri fixe; raportează scorul mediu (țevi trecute) $\pm$ deviația standard și numărul de noduri/parametri.
  - **Teste de stres live:** Aplică Testul de zgomot (+10 coloane $\mathcal{N}(0, 1)$) și Testul de rotație ortogonală. **Atenție:** În bucla live de inferență, aplică exact același scaler/zgomot/matrice $R$ ca la antrenare asupra fiecărei observații $s_t$.
- [x] **Verificare:** Rulează `python -m src.run_flappy --smoke` (ex. 5 episoade), apoi rularea completă de 50 de episoade.

### Etapa 5: Vizualizare și Export LaTeX (`visualize.py`)
- [x] Generează grafice vectoriale cu stil academic curat (fonturi lizibile la 10pt, `dpi=300`):
  - `results/figures/stress_tests.pdf`: 2 subplot-uri alăturate — stânga: degradarea acurateței medii în funcție de procentul de caracteristici de zgomot; dreapta: bar chart comparativ Original vs. Rotat.
  - `results/figures/flappy_pareto.pdf`: Număr de noduri/parametri (axă logaritmică) vs. Scor live în Flappy Bird pentru DT (pruned), XGBoost și MLP.
- [x] Generează automat tabele LaTeX cu `booktabs` (`media ± std`):
  - `results/tables/table_openml.tex`
  - `results/tables/table_flappy.tex`
  - `results/tables/table_hyperparams.tex` (opțional pentru Appendix, din metadata salvată).
- [x] **Verificare:** Confirmă existența tuturor fișierelor `.pdf` și `.tex` și lipsa valorilor `NaN` în tabele.

### Etapa 6: Pregătirea pentru Extended Abstract (LaTeX, max. 2 pagini)
- [ ] Nu face parte din execuția automată de cod, dar toate livrabilele din Etapa 5 trebuie să fie pregătite pentru includerea directă într-un document LaTeX de max. 2 pagini (font 10pt), cu detalii secundare (hiperparametri, tabele extinse) pregătite pentru un eventual Appendix.