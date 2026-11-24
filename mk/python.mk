##@ Pipeline Python (senza Gazebo)
# ------------------------------------------------------------------ variabili configurabili
# Generazione task
HAND        ?= left
HANDS       ?= left right
NO_VARIANTS ?= 0
NO_PLOTS    ?= 0
TASK_FLAGS  ?=

# Rendering 3D e video
FPS         ?= 30
STEP        ?=
VIEWS       ?= auto
DPI         ?= 100
TMIN        ?=
TMAX        ?=
NO_AUDIO    ?= 0
NO_TRACE    ?= 0
FRAME_TIMES ?= 0.0 0.6 1.2 1.8

# Dinamica inversa
WIN         ?= 11
TAU_FINGER  ?=
TAU_WRIST   ?=

# Extra flags opzionali per workspace / viewer / studio controllo
WS_FLAGS    ?=
CTRL_FLAGS  ?=

TASK7_NAME  ?= task7_duet

# ------------------------------------------------------------------ risoluzione file .npz
NPZ         := $(wildcard $(TRAJ)/task[1-7]_*.npz)
NAMES       := $(patsubst $(TRAJ)/%.npz,%,$(NPZ))

NPZ_1       := $(TRAJ)/task1_wave.npz
NPZ_2       := $(TRAJ)/$(T2NAME).npz
NPZ_3       := $(TRAJ)/task3_chord_C4E4G4.npz
NPZ_3_roll  := $(TRAJ)/task3_chord_C4E4G4_roll.npz
NPZ_3_wrist := $(TRAJ)/task3_chord_C4E4G4_wrist_assist.npz
NPZ_3_5f    := $(TRAJ)/task3_chord_C4D4E4F4G4.npz
NPZ_4       := $(TRAJ)/task4_octave_jump_7.npz
NPZ_5       := $(TRAJ)/task5_scale_$(HAND).npz
NPZ_5_left  := $(TRAJ)/task5_scale_left.npz
NPZ_5_right := $(TRAJ)/task5_scale_right.npz
NPZ_6       := $(TRAJ)/task6_fra_martino.npz
NPZ_7       := $(TRAJ)/$(TASK7_NAME).npz

# Se passi TASK=1|2|3|3_roll|3_wrist|3_5f|4|5|5_left|5_right|6|7 seleziona quel file, altrimenti usa FILE
TASK        ?=
TARGET_FILE  = $(if $(TASK),$(NPZ_$(TASK)),$(FILE))

# ------------------------------------------------------------------ composizione flag CLI
RUN_FLAGS    = $(if $(filter 1 true yes,$(NO_VARIANTS)),--no-variants) \
               $(if $(filter 1 true yes,$(NO_PLOTS)),--no-plots) \
               $(TASK_FLAGS)

RENDER_RATE  = $(if $(STEP),--step $(STEP),--fps $(FPS))
RENDER_OPTS  = --views $(VIEWS) --dpi $(DPI) \
               $(if $(TMIN),--tmin $(TMIN)) \
               $(if $(TMAX),--tmax $(TMAX)) \
               $(if $(filter 1 true yes,$(NO_AUDIO)),--no-audio) \
               $(if $(filter 1 true yes,$(NO_TRACE)),--no-trace)

DYN_OPTS     = --win $(WIN) \
               $(if $(TAU_FINGER),--tau-finger $(TAU_FINGER)) \
               $(if $(TAU_WRIST),--tau-wrist $(TAU_WRIST))

REQUIRED := scripts/run_tasks.py scripts/play_task.py scripts/dynamics_task.py \
            scripts/verify_dynamics.py scripts/render_task.py scripts/run_analysis.py \
            scripts/run_control_study.py scripts/view_workspace.py scripts/view_robot.py \
            scripts/view_task1.py scripts/view_task2.py scripts/render_hand_preview.py \
            src/hand_robot/tasks/registry.py src/hand_robot/piano/keybed.py \
            src/hand_robot/dynamics/analysis.py src/hand_robot/visualization/renderer.py

# Helper interno: controlla che TARGET_FILE sia valido ed esista
define check_target
	@if [ -z "$(TARGET_FILE)" ]; then \
		echo "ERRORE: TASK='$(TASK)' non riconosciuto. Valori validi: 1 2 3 3_roll 3_wrist 3_5f 4 5 5_left 5_right 6 7"; \
		exit 1; \
	fi
	@if [ ! -f "$(TARGET_FILE)" ]; then \
		echo "File non trovato: $(TARGET_FILE)"; \
		echo "Generalo prima con: make task1..task7  (oppure make trajectories)"; \
		exit 1; \
	fi
endef

.PHONY: check test test-full verify list-traj \
        trajectories tasks-all task1 task2 task3 task4 task5 task6 task7 \
        view video snap crossing listen sound dyn dyn-save inspect \
        piano dynamics frames videos analysis all demo \
        workspace view-robot hand-preview view-task1 view-task2 analysis-report control-study \
        clean-stamps clean-outputs

##@ Ambiente e Controlli (Python)
check: ## controlla Python, librerie, hand_robot, ffmpeg, sounddevice e script richiesti
	@$(PY) -c "import sys; print('python:', sys.version.split()[0])"
	@$(PY) -c "import numpy, scipy, matplotlib, yaml; print('numpy/scipy/matplotlib/yaml: ok')"
	@$(PY) -c "from hand_robot.tasks.common import Scene; from hand_robot.tasks.registry import build_jobs; print('hand_robot (Scene + registry): ok')"
	@which ffmpeg >/dev/null 2>&1 && echo "ffmpeg: trovato (MP4 con audio)" || echo "ffmpeg: assente (animazioni in GIF senza audio)"
	@$(PY) -c "import sounddevice" >/dev/null 2>&1 && echo "sounddevice: ok" || echo "sounddevice: assente (--play usera' afplay/aplay)"
	@missing=0; for f in $(REQUIRED); do [ -f $$f ] || { echo "MANCA: $$f"; missing=1; }; done; [ $$missing -eq 0 ] && echo "file richiesti: tutti presenti"
	@if ls src/hand_robot/tasks/task7_*.py >/dev/null 2>&1; then \
		echo "task 7 (due mani): modulo presente"; \
	else \
		echo "task 7 (due mani): non ancora implementato (stub pronto)"; \
	fi

test: ## esegue la suite di test Python (pytest)
	@$(PYTEST) -v tests/

test-full: gz-assets test ## rigenera asset URDF + esegue tutta la suite di test

verify: build/verify.stamp ## verifica fisica del modello dinamico (energia, gravita', M(q))

build/verify.stamp: scripts/verify_dynamics.py src/hand_robot/dynamics/rigid_body.py
	@mkdir -p $(@D)
	@MPLBACKEND=Agg $(PY) scripts/verify_dynamics.py --save
	@touch $@

list-traj: ## elenca le traiettorie .npz attualmente presenti in data/trajectories/
	@ls -lh $(TRAJ)/*.npz 2>/dev/null || echo "Nessun file .npz trovato in $(TRAJ)/"

##@ Generazione Traiettorie (Task 1-7)
trajectories: ## genera tutti i task disponibili senza figure (NO_VARIANTS=1 per saltare le varianti)
	@$(PY) scripts/run_tasks.py --no-plots $(RUN_FLAGS)

tasks-all: ## genera tutti i task disponibili + figure di riepilogo + data/metrics.json
	@$(PY) scripts/run_tasks.py $(RUN_FLAGS)

task1: ## Task 1: saluto in spazio libero (NO_PLOTS=1 per saltare i plot)
	@$(PY) scripts/run_tasks.py --tasks 1 $(RUN_FLAGS)

task2: ## Task 2: singolo tasto (FINGER=thumb|index|middle|ring|little, oppure FINGERS="...")
	@$(PY) scripts/run_tasks.py --tasks 2 --fingers $(if $(FINGERS),$(FINGERS),$(FINGER)) $(RUN_FLAGS)

task3: ## Task 3: accordo C-E-G + varianti (NO_VARIANTS=1 per la sola triade)
	@$(PY) scripts/run_tasks.py --tasks 3 $(RUN_FLAGS)

task4: ## Task 4: salto d'ottava con carrello
	@$(PY) scripts/run_tasks.py --tasks 4 $(RUN_FLAGS)

task5: ## Task 5: scala di Do maggiore con passaggio del pollice (HANDS="left right" o HANDS=left)
	@$(PY) scripts/run_tasks.py --tasks 5 --hands $(HANDS) $(RUN_FLAGS)

task6: ## Task 6: Fra Martino (mano destra)
	@$(PY) scripts/run_tasks.py --tasks 6 $(RUN_FLAGS)

task7: ## Task 7 [futuro]: brano a due mani (attivo appena aggiungi tasks/task7_*.py + registry.py)
	@if ls src/hand_robot/tasks/task7_*.py >/dev/null 2>&1; then \
		$(PY) scripts/run_tasks.py --tasks 7 $(RUN_FLAGS); \
	else \
		echo "Task 7 (due mani) non ancora implementato."; \
		echo "Quando sara' pronto:"; \
		echo "  1. Crea src/hand_robot/tasks/task7_<nome>.py (output: $(TRAJ)/$(TASK7_NAME).npz)"; \
		echo "  2. Registralo in src/hand_robot/tasks/registry.py (task_id=7) e run_tasks.py (choices=range(1, 8))"; \
		echo "  3. Lancia: make task7  &&  make video TASK=7 FPS=20"; \
	fi

##@ Operazioni su Singolo Task (usa TASK=1|2|3|3_roll|3_wrist|3_5f|4|5|5_left|5_right|6|7 oppure FILE=...)
view: ## animazione 3D interattiva con mesh (FPS=, STEP=, VIEWS=, TMIN=, TMAX=, NO_TRACE=1)
	$(check_target)
	@$(PY) scripts/render_task.py "$(TARGET_FILE)" $(RENDER_RATE) $(RENDER_OPTS)

video: ## salva video MP4+audio/GIF del singolo task (FPS=, STEP=, VIEWS=, DPI=, TMIN=, TMAX=, NO_AUDIO=1)
	$(check_target)
	@$(PY) scripts/render_task.py "$(TARGET_FILE)" --save $(RENDER_RATE) $(RENDER_OPTS)

snap: ## salva PNG del singolo task agli istanti FRAME_TIMES (VIEWS=, DPI=)
	$(check_target)
	@$(PY) scripts/render_task.py "$(TARGET_FILE)" --frame $(FRAME_TIMES) --views $(VIEWS) --dpi $(DPI)

crossing: ## salva sequenza PNG dei passaggi del pollice (Task 5: default HAND=left)
	@$(MAKE) _crossing_run TARGET_FILE="$(if $(TASK),$(NPZ_$(TASK)),$(NPZ_5))"

_crossing_run:
	$(check_target)
	@$(PY) scripts/render_task.py "$(TARGET_FILE)" --crossing --views $(VIEWS) --dpi $(DPI)

listen: ## riproduce subito l'audio del pianoforte Python per il singolo task
	$(check_target)
	@$(PY) scripts/play_task.py "$(TARGET_FILE)" --play --no-plot

sound: ## genera WAV, JSON eventi e grafico tasti del singolo task (NO_PLOTS=1 per saltare il PNG)
	$(check_target)
	@MPLBACKEND=Agg $(PY) scripts/play_task.py "$(TARGET_FILE)" --save $(if $(filter 1 true yes,$(NO_PLOTS)),--no-plot)

dyn: ## dinamica inversa interattiva del singolo task (WIN=, TAU_FINGER=, TAU_WRIST=)
	$(check_target)
	@$(PY) scripts/dynamics_task.py "$(TARGET_FILE)" $(DYN_OPTS)

dyn-save: ## salva JSON + grafico dinamica del singolo task (WIN=, TAU_FINGER=, TAU_WRIST=)
	$(check_target)
	@MPLBACKEND=Agg $(PY) scripts/dynamics_task.py "$(TARGET_FILE)" --save $(DYN_OPTS)

inspect: ## esegue sound + dyn-save + snap per il singolo task selezionato (TASK=... o FILE=...)
	$(check_target)
	@$(MAKE) sound TARGET_FILE="$(TARGET_FILE)"
	@$(MAKE) dyn-save TARGET_FILE="$(TARGET_FILE)"
	@$(MAKE) snap TARGET_FILE="$(TARGET_FILE)"

demo: ## prova rapida completa sul Task 2 (FINGER=thumb|index|middle|ring|little)
	@$(PY) scripts/run_tasks.py --tasks 2 --fingers $(FINGER) --no-plots
	@$(MAKE) inspect TASK=2 FINGER=$(FINGER)

##@ Pipeline Batch Incrementale (tutti gli .npz in data/trajectories/task[1-7]_*.npz)
AUDIO := $(patsubst %,build/audio/%.stamp,$(NAMES))
DYN   := $(patsubst %,build/dynamics/%.stamp,$(NAMES))
FRM   := $(patsubst %,build/frames/%.stamp,$(NAMES))
VID   := $(patsubst %,build/video/%.stamp,$(NAMES))

build/audio/%.stamp: $(TRAJ)/%.npz scripts/play_task.py src/hand_robot/piano/keybed.py src/hand_robot/audio/from_tasks.py
	@mkdir -p $(@D)
	@MPLBACKEND=Agg $(PY) scripts/play_task.py $< --save
	@touch $@

build/dynamics/%.stamp: $(TRAJ)/%.npz scripts/dynamics_task.py src/hand_robot/dynamics/analysis.py
	@mkdir -p $(@D)
	@MPLBACKEND=Agg $(PY) scripts/dynamics_task.py $< --save $(DYN_OPTS)
	@touch $@

build/frames/%.stamp: $(TRAJ)/%.npz scripts/render_task.py src/hand_robot/visualization/renderer.py
	@mkdir -p $(@D)
	@$(PY) scripts/render_task.py $< --frame $(FRAME_TIMES) --views $(VIEWS) --dpi $(DPI)
	@touch $@

build/video/%.stamp: $(TRAJ)/%.npz scripts/render_task.py src/hand_robot/visualization/renderer.py
	@mkdir -p $(@D)
	@$(PY) scripts/render_task.py $< --save $(RENDER_RATE) $(RENDER_OPTS)
	@touch $@

piano: $(AUDIO) ## batch: note, WAV, JSON e grafico tasti per tutte le traiettorie
dynamics: $(DYN) ## batch: dinamica inversa, coppie e forza carrello per tutte le traiettorie
frames: $(FRM) ## batch: PNG delle pose (FRAME_TIMES) per tutte le traiettorie
videos: $(VID) ## batch: video MP4/GIF di tutti i task (usa make -j4 videos FPS=20)

analysis: verify piano dynamics frames ## batch completo: verify + piano + dynamics + frames

all: ## pipeline completa: genera tutti i task + analysis + report tesi (senza video)
	@$(MAKE) trajectories NO_VARIANTS=$(NO_VARIANTS) TASK_FLAGS="$(TASK_FLAGS)"
	@$(MAKE) analysis
	@$(MAKE) analysis-report

JOBS ?= 4

full: ## genera TUTTO: traiettorie + figure task + audio + dinamica + frame + report + video in parallelo
	@$(MAKE) tasks-all NO_VARIANTS=$(NO_VARIANTS) TASK_FLAGS="$(TASK_FLAGS)"
	@$(MAKE) analysis
	@$(MAKE) analysis-report
	@$(MAKE) -j$(JOBS) videos FPS=$(FPS) VIEWS=$(VIEWS) DPI=$(DPI)

##@ Spazio di Lavoro, Visualizzatori e Studi Tesi
workspace: ## spazio di lavoro raggiungibile, proiezioni e spazio dei giunti (WS_FLAGS=...)
	@$(PY) scripts/view_workspace.py $(WS_FLAGS)

view-robot: ## visualizzazione statica del modello cinematico della mano
	@$(PY) scripts/view_robot.py

hand-preview: ## rendering delle viste statiche della mano con mesh procedurali
	@$(PY) scripts/render_hand_preview.py

view-task1: ## visualizzatore dedicato del Task 1 (pose saluto)
	@$(PY) scripts/view_task1.py

view-task2: ## visualizzatore interattivo a scheletro del Task 2 (FINGER=...)
	@$(PY) scripts/view_task2.py --finger $(FINGER)

analysis-report: ## ellissoidi di manipolabilita', dinamica inversa e validazione IK -> data/analysis.json
	@$(PY) scripts/run_analysis.py

control-study: ## studio comparativo controllori (giunti, operativo, impedenza, ibrido) -> data/control_study.json
	@$(PY) scripts/run_control_study.py $(CTRL_FLAGS)

##@ Pulizia Python
clean-stamps: ## cancella solo i file .stamp in build/ per forzare la riesecuzione delle analisi
	@rm -rf build

clean-outputs: ## cancella solo output Python e stamp (preserva .venv e Gazebo)
	@rm -rf build data/audio data/dynamics docs/videos
	@rm -f data/metrics.json data/task_metrics.json data/dynamics_verification.json
	@rm -f $(TRAJ)/*.npz
	@rm -f docs/images/tasks/*_keys.png docs/images/tasks/*_dynamics.png docs/images/tasks/*_t*.png