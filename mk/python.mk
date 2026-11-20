##@ Pipeline Python (senza Gazebo)
FPS         ?= 30
VIEWS       ?= auto
FRAME_TIMES ?= 0.0 0.6 1.2 1.8
TRAJ_FLAGS  ?=

NPZ         := $(wildcard $(TRAJ)/task[1-4]_*.npz)
NAMES       := $(patsubst $(TRAJ)/%.npz,%,$(NPZ))
# task 5 (task5_touch_*, task5rb_*) is analysed by its own controller: here only sound and pictures
NAMES5      := $(patsubst $(TRAJ)/%.npz,%,$(wildcard $(TRAJ)/task5*.npz))
NAMES_ALL   := $(NAMES) $(NAMES5)

REQUIRED := scripts/export_trajectories.py scripts/play_task.py scripts/dynamics_task.py \
            scripts/verify_dynamics.py scripts/render_task.py scripts/run_tasks.py \
            scripts/run_task5_rigid.py scripts/view_task2.py src/hand_robot/piano/keybed.py

.PHONY: check test trajectories baseline analysis-py task5 all-py verify piano dynamics frames videos \
        analysis all demo view-task2 view listen dyn clean-outputs

check: ## controlla Python, librerie, hand_robot/Scene, ffmpeg e script richiesti
	@$(PY) -c "import sys; print('python', sys.version.split()[0])"
	@$(PY) -c "import numpy, scipy, matplotlib, yaml; print('numpy/scipy/matplotlib/yaml: ok')"
	@$(PY) -c "from hand_robot.tasks.common import Scene; print('hand_robot (Scene): ok')"
	@which ffmpeg >/dev/null 2>&1 && echo "ffmpeg: trovato (MP4 con audio)" || echo "ffmpeg: assente (le animazioni escono in GIF senza audio)"
	@$(PY) -c "import sounddevice" >/dev/null 2>&1 && echo "sounddevice: ok" || echo "sounddevice: assente (--play usera' aplay/afplay)"
	@missing=0; for f in $(REQUIRED); do [ -f $$f ] || { echo "MANCA: $$f"; missing=1; }; done; [ $$missing -eq 0 ] && echo "script richiesti: tutti presenti"

test: gz-assets ## esegue la suite di test (pytest)
	@$(PYTEST) tests/

# ------------------------------------------------------------------ traiettorie e metriche
trajectories: ## task 1-4 -> data/trajectories/*.npz e data/task_metrics.json (TRAJ_FLAGS=--no-variants)
	@$(PY) scripts/export_trajectories.py $(TRAJ_FLAGS)

baseline: ## risultati modello semplificato (scripts/run_tasks.py -> data/metrics.json)
	@$(PY) scripts/run_tasks.py

analysis-py: baseline ## ellissoidi, dinamica inversa, statica -> data/analysis.json
	@$(PY) scripts/run_analysis.py

task5: baseline ## task 5: controllo nello spazio operativo su corpi rigidi (~2 min)
	@$(PY) scripts/run_task5_rigid.py

all-py: test baseline analysis-py task5 ## suite completa: test + baseline + analysis-py + task5

verify: build/verify.stamp ## verifica modello dinamico (energia, gravita', matrice di massa)

build/verify.stamp: scripts/verify_dynamics.py src/hand_robot/dynamics/rigid_body.py
	@mkdir -p $(@D)
	@MPLBACKEND=Agg $(PY) scripts/verify_dynamics.py --save
	@touch $@

# ------------------------------------------------------------------ analisi incrementali per traiettoria (stamp)
AUDIO := $(patsubst %,build/audio/%.stamp,$(NAMES_ALL))
DYN   := $(patsubst %,build/dynamics/%.stamp,$(NAMES))
FRM   := $(patsubst %,build/frames/%.stamp,$(NAMES_ALL))
VID   := $(patsubst %,build/video/%.stamp,$(NAMES_ALL))

build/audio/%.stamp: $(TRAJ)/%.npz scripts/play_task.py src/hand_robot/piano/keybed.py
	@mkdir -p $(@D)
	@MPLBACKEND=Agg $(PY) scripts/play_task.py $< --save
	@touch $@

build/dynamics/%.stamp: $(TRAJ)/%.npz scripts/dynamics_task.py
	@mkdir -p $(@D)
	@MPLBACKEND=Agg $(PY) scripts/dynamics_task.py $< --save
	@touch $@

build/frames/%.stamp: $(TRAJ)/%.npz scripts/render_task.py
	@mkdir -p $(@D)
	@$(PY) scripts/render_task.py $< --frame $(FRAME_TIMES) --views $(VIEWS)
	@touch $@

build/video/%.stamp: $(TRAJ)/%.npz scripts/render_task.py
	@mkdir -p $(@D)
	@$(PY) scripts/render_task.py $< --save --fps $(FPS) --views $(VIEWS)
	@touch $@

piano: $(AUDIO) ## note, WAV, JSON e figura dei tasti per ogni traiettoria (task 1-5)
dynamics: $(DYN) ## dinamica inversa, coppie, limiti e forza carrello per ogni traiettoria (task 1-4)
frames: $(FRM) ## PNG delle pose (FRAME_TIMES) con le mesh (task 1-5)
videos: $(VID) ## video MP4/GIF con mesh e traccia (task 1-5: lento, usa make -j4 videos)

analysis: verify piano dynamics frames ## esegue verify + piano + dynamics + frames

all: ## pipeline completa: trajectories 1-4 + task5 + analysis (senza video)
	@$(MAKE) trajectories TRAJ_FLAGS="$(TRAJ_FLAGS)"
	@$(MAKE) task5
	@$(MAKE) analysis

# ------------------------------------------------------------------ ispezione singolo task
demo: ## prova rapida: task 2 con FINGER=<thumb|index|middle|ring|little>
	@$(PY) scripts/export_trajectories.py --tasks 2 --fingers $(FINGER)
	@$(MAKE) build/audio/$(T2NAME).stamp build/dynamics/$(T2NAME).stamp build/frames/$(T2NAME).stamp

view-task2: ## visualizzatore a scheletro del task 2 (FINGER=...)
	@$(PY) scripts/view_task2.py --finger $(FINGER)

view: ## animazione 3D con mesh di una traiettoria (FILE=...)
	@$(PY) scripts/render_task.py $(FILE) --views $(VIEWS) --fps $(FPS)

listen: ## suona il pianoforte Python per una traiettoria (FILE=...)
	@$(PY) scripts/play_task.py $(FILE) --play

dyn: ## tabella di dinamica di una traiettoria (FILE=...)
	@$(PY) scripts/dynamics_task.py $(FILE)

clean-outputs: clean ## cancella output Python (audio, dinamica, video, frame 1-5, npz 1-4; non tocca task 5 e metrics.json)
	@rm -rf data/audio data/dynamics docs/videos
	@rm -f data/task_metrics.json data/dynamics_verification.json
	@rm -f $(TRAJ)/task[1-4]_*.npz
	@rm -f docs/images/tasks/task[1-5]*_keys.png docs/images/tasks/task[1-4]_*_dynamics.png docs/images/tasks/task[1-5]*_t*.png