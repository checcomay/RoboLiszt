# RoboLiszt 🎹🤖

<p>
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/NumPy-Scientific-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-Dynamics%20%26%20Audio-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square&logo=ros&logoColor=white" alt="ROS 2 Jazzy">
  <img src="https://img.shields.io/badge/Gazebo-Harmonic-E95420?style=flat-square&logo=gazebo&logoColor=white" alt="Gazebo Harmonic">
  <img src="https://img.shields.io/badge/LaTeX-Relazione-008080?style=flat-square&logo=latex&logoColor=white" alt="LaTeX">
  <img src="https://img.shields.io/badge/Manipolatore-20%20DoF-6F42C1?style=flat-square" alt="20 DoF">
  <img src="https://img.shields.io/badge/Tasks-7%20Validati-2EA44F?style=flat-square" alt="7 Tasks validati">
</p>

**RoboLiszt** è un framework di modellazione, simulazione e controllo per una **mano robotica antropomorfa a 20 gradi di libertà** (polso a 2 DoF + 5 dita con topologia cinematica ad albero, montata su un carrello traslante a 3 assi), progettata per eseguire task di manipolazione fine al pianoforte. 
Il nome unisce il virtuosismo pianistico di Franz Liszt al rigore deterministico della robotica.

Il progetto implementa l'intera catena di simulazione in **Python puro** (senza dipendenze obbligatorie da motori esterni), affiancata da un pacchetto opzionale **ROS 2 Jazzy / Gazebo Harmonic** e dalla relazione tecnica in **LaTeX**:

* **Cinematica e ridondanza:** modello Denavit-Hartenberg ramificato, cinematica diretta, Jacobiano geometrico, analisi dello spazio di lavoro, ellissoidi di manipolabilità (velocità, forza, accelerazione) e cinematica inversa multi-dito con *Damped Least Squares* (DLS).
* **Dinamica e controllo:** dinamica inversa a corpi rigidi (formulazione ricorsiva di Newton-Eulero, RNEA) con accelerazione del carrello e reazioni dei tasti, modello ridotto per lo studio comparativo dei controllori (spazio dei giunti, spazio operativo, impedenza e controllo ibrido posizione/forza).
* **Pianoforte fisico e sintesi audio:** simulazione 1-DoF massa-molla-smorzatore dei tasti a 2 kHz (`KeyBed`), rilevamento degli eventi di pressione/velocità MIDI e sintesi additiva pianistica offline in WAV.
* **Visualizzazione 3D:** rendering con mesh procedurali della mano e tastiera animata (anteprima interattiva, frame PNG e video MP4 con audio sincronizzato via `ffmpeg`).

---

## Struttura del repository

```text
RoboLiszt/
├── Makefile                 # Entry point unico (include mk/*.mk e delega a docs/Makefile)
├── mk/
│   ├── python.mk            # Pipeline Python completa (task, audio, dinamica, video, analisi)
│   └── gazebo.mk            # Build e simulazione opzionale ROS 2 / Gazebo (prefisso gz-)
├── src/hand_robot/          # Libreria core (config, model, kinematics, dynamics, control, piano, audio, planning, tasks, visualization)
├── scripts/                 # CLI (run_tasks.py, play_task.py, dynamics_task.py, render_task.py, run_analysis.py, ...)
├── gazebo/                  # Generatore URDF/SDF e pacchetto ROS 2 roboliszt_gazebo
├── docs/                    # Relazione LaTeX, immagini generate e video
├── data/                    # Traiettorie (.npz), audio (.wav/.json), metriche e risultati dinamici
└── tests/                   # Suite di test automatici (pytest)
```

---

## Task disponibili

| Task | Descrizione                                                      | File di output principale |
| :--- |:-----------------------------------------------------------------| :--- |
| **Task 1** | Saluto in spazio libero (*wave*)                                 | `task1_wave.npz` |
| **Task 2** | Pressione singolo tasto (C4–G4 per tutte e 5 le dita)            | `task2_press_<finger>_<note>.npz` |
| **Task 3** | Accordo C4–E4–G4 + varianti (arpeggiato, *wrist assist*, 5 dita) | `task3_chord_C4E4G4*.npz` |
| **Task 4** | Salto d'ottava coordinato con traslazione del carrello           | `task4_octave_jump_7.npz` |
| **Task 5** | Scala di Do maggiore con passaggio del pollice                   | `task5_scale_<left\|right>.npz` |
| **Task 6** | Esecuzione melodica di *Fra Martino*                             | `task6_fra_martino.npz` |
| **Task 7** | Esecuzione di un brano a due mani sincronizzate                  | `task7_duet.npz` |

---

## Comandi principali del Makefile

### 0. Inizializzazione del repository

* Genera la cartella `.venv` e installa le dipendenze Python
    ```bash
    make setup
    make setup-sound    # opzionale: installa sounddevice per la riproduzione diretta
    make check          # verifica Python, librerie, ffmpeg e moduli richiesti
    ```
* Esegue la suite `pytest`:
    ```bash
    make test
    ```
* Mostra l'elenco completo dei comandi e delle variabili:
    ```bash
    make test
    make help
    ```

### 1. Generazione dei Task (traiettorie & metriche)

* Genera tutti i task disponibili (`.npz`) senza figure:
    ```bash
    make trajectories
    ```
* Genera tutti i task + figure di riepilogo + `data/metrics.json`:
    ```bash
    make task1                         # Task 1: saluto
    make task2 FINGER=middle           # Task 2: dito singolo (thumb|index|middle|ring|little)
    make task3                         # Task 3: accordo + varianti (NO_VARIANTS=1 per sola triade)
    make task4                         # Task 4: salto d'ottava
    make task5 HANDS="left right"      # Task 5: scala di Do maggiore (o HANDS=left)
    make task6                         # Task 6: Fra Martino
    make task7                         # Task 7: brano a due mani (attivo quando implementato)
    ```
* Genera simultaneamente tutti i task in un colpo solo:
    ```bash
    make tasks-all
    ```

* Elenca i file `.npz` generati in `data/trajectories/`:
    ```bash
    make list-traj
    ```

### 2. Operazioni su un singolo task (`TASK=` o `FILE=`)

Tutti i comandi seguenti accettano `TASK=1|2|3|3_roll|3_wrist|3_5f|4|5|5_left|5_right|6|7` (oppure `FILE=percorso/file.npz`):

* Animazione 3D interattiva con mesh:
    ```bash
    make view TASK=5 HAND=left STEP=6 VIEWS=iso,top
    ```
* Genera MP4 con audio (o GIF se manca `ffmpeg`):
    ```bash
    make video TASK=6 FPS=20 VIEWS=iso,top DPI=120
    ```
* Salva frame PNG a istanti specifici:
    ```bash
    make snap TASK=2 FRAME_TIMES="0.0 0.6 1.2"
    ```
* Sequenza PNG dei passaggi del pollice (Task 5):
    ```bash
    make crossing HAND=left VIEWS=iso,top
    ```
* Ascolta subito il pianoforte Python:
    ```bash
    make listen TASK=6
    ```
* Salva WAV, JSON eventi e grafico tasti:
    ```bash
    make sound TASK=5 HAND=left
    ```
* Dinamica inversa interattiva (coppie/carrello):
    ```bash
    make dyn TASK=5 TAU_FINGER=0.25 WIN=15
    ```
* Salva JSON e grafico dinamica:
    ```bash
    make dyn-save TASK=4
    ```
* Esegue `sound` + `dyn-save` + snap sul task:
    ```bash
    make inspect TASK=3
    ```
* Prova rapida end-to-end sul Task 2:
    ```bash
    make demo FINGER=index
    ```

### 3. Pipeline completa (batch incrementale)

Le analisi usano file `.stamp` in `build/`: ogni step viene rieseguito solo se cambia la traiettoria `.npz` o lo script corrispondente.

* Verifica fisica RNEA (energia, gravità, $M(q)$):
    ```bash
    make verify
    ```
* Genera WAV, JSON e grafici tasti per tutti i task:
    ```bash
    make piano
    ```
* Dinamica inversa per tutti i task:
    ```bash
    make dynamics
    ```
* Frame PNG di tutti i task:
    ```bash
    make frames
    ```
* Genera tutti i video (in parallelo su 4 core):
    ```bash
    make -j4 videos FPS=20 VIEWS=iso,top
    ```
* Pipeline completa (tranne i video):
    ```bash
    make all
    ```
* Pipeline completa (traiettorie + analisi + audio + video):
    ```bash
    make all && make -j4 videos FPS=20 VIEWS=iso,top
    ```

### 4. Spazio di lavoro, visualizzatori e studi per la relazione

* Spazio di lavoro raggiungibile, proiezioni e limiti articolari:
    ```bash
    make workspace
    ```
* Vista statica del modello cinematico:
    ```bash
    make view-robot
    ```
* Viste statiche con mesh procedurali:
    ```bash
    make hand-preview
    ```
* Visualizzatore dedicato al task 1:
    ```bash
    make view-task1
    ```
* Visualizzatore interattivo a scheletro del task 2 (`FINGER=...`):
    ```bash
    make view-task2
    ```
* Ellissoidi di manipolabilità, ID e validazione IK (`data/analysis.json`):
    ```bash
    make analysis-report
    ```
* Studio comparativo dei controllori (`data/control_study.json`): 
    ```bash
    make control-study
    ```

### 5. Simulazione gazebo / ROS 2

* Genera URDF/SDF/mesh e compila `roboliszt_gazebo.py`:
    ```bash
    make gz-build
    ```
* **[Terminale 1]** Avvia Gazebo:
    ```bash
    make gz-sim SOUND=1 SOUND_BACKEND=aplay
    ```
* **[Terminale 2]** Esegue un task (`gz-task1`...`gz-task7`)
    ```bash
    make gz-task2 FINGER=middle
    ```
* Chiude forzatamente Gazebo e i nodi ROS 2:
    ```bash
    make gz-kill
    ```

### 6. Relazione LaTeX

* Compila il PDF della relazioe in `docs/`:
    ```bash
    make docs
    ```

---

## Variabili principali configurabili

| Variabile | Default | Descrizione                                                                                                     |
| :--- | :--- |:----------------------------------------------------------------------------------------------------------------|
| `TASK` | *(vuoto)* | Selettore rapido del task (`1`, `2`, `3`, `3_roll`, `3_wrist`, `3_5f`, `4`, `5`, `5_left`, `5_right`, `6`, `7`) |
| `FILE` | `task2_press_middle_E4.npz` | Percorso esplicito a un `.npz` (usato se `TASK` non è impostato)                                                |
| `FINGER` | `middle` | Dito per il Task 2 (`thumb`, `index`, `middle`, `ring`, `little`)                                               |
| `HAND` / `HANDS` | `left` / `left right` | Mano per il Task 5 (`left`, `right`)                                                                            |
| `FPS` / `STEP` | `30` / *(vuoto)* | Frame rate di `view`/`video` (`STEP` prevale su `FPS` per anteprime rapide)                                     |
| `VIEWS` | `auto` | Viste 3D (`auto` oppure lista separata da virgola: `iso,side,top,top`)                                          |
| `DPI` | `100` | Risoluzione di immagini e video                                                                                 |
| `TMIN` / `TMAX` | *(vuoto)* | Finestra temporale [s] per tagliare animazioni o clip                                                           |
| `NO_AUDIO` / `NO_TRACE` | `0` / `0` | Imposta a `1` per disattivare l'audio nel video o il pannello tracce inferiore                                  |
| `NO_VARIANTS` / `NO_PLOTS` | `0` / `0` | Salta le varianti (Task 3 / seconda mano Task 5) o la generazione dei plot                                      |
| `WIN` / `TAU_FINGER` / `TAU_WRIST` | `11` / da YAML | Finestra Savitzky-Golay e limiti di coppia personalizzati per `dyn` / `dyn-save`                                |

---

## Pulizia e ripristino del repository

| Comando | Effetto |
| :--- | :--- |
| `make clean` | Rimuove tutti i file di build, log e cache (`build/`, `__pycache__/`, `.pytest_cache/`, `*.log`), l'ambiente virtuale `.venv/`, i temporanei LaTeX (`docs/.build/`), gli asset generati da `gazebo/generate.py`, le cartelle `build/`/`install/`/`log/` del workspace ROS 2 e gli eventuali `bag_*`. Preserva gli output già calcolati (`data/`, `docs/images/`, `docs/videos/`). |
| `make reset` | **Ripristino allo stato iniziale del repository GitHub:** esegue `make clean` ed elimina tutti gli output generati (traiettorie, audio, dinamiche, file JSON/PKL, video, grafici generati e PDF compilato). Preserva esclusivamente il codice sorgente, i sorgenti LaTeX (`docs/chapters/`, `main.tex`, `style.sty`, `references.bib`) e le immagini statiche in `docs/images/public/`. |
| `make clean-outputs` | Rimuove solo gli output generati dalla pipeline Python e gli stamp in `build/`, senza eliminare `.venv/` né la build Gazebo/ROS 2. |
| `make docs-clean` | Rimuove solo i file temporanei della compilazione LaTeX (`docs/.build/`). |
| `make gz-clean-gen` | Rimuove solo URDF, SDF, mesh OBJ e YAML generati da `gazebo/generate.py`. |
| `make gz-clean-ws` | Rimuove solo `build/`, `install/` e `log/` del pacchetto `roboliszt_gazebo` nel workspace ROS 2. |

Per ripartire completamente da zero (come dopo un `git clone` pulito):

```bash
make reset
make setup
make check
make trajectories
```

---

## Autore

**Francesco Maggio**  
Laurea Magistrale in Ingegneria Informatica — *Università del Salento*  
Progetto realizzato per il corso di **Fondamenti di Robotica**
