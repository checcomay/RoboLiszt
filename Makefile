# ==============================================================================
# RoboLiszt - Makefile principale (entry point unico)
# Esegui `make` o `make help` per l'elenco dei comandi.
# ==============================================================================
SHELL := /bin/bash
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

# ------------------------------------------------------------------ variabili condivise
VENV          ?= .venv
PY            ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
PYTEST        ?= $(if $(wildcard $(VENV)/bin/pytest),$(VENV)/bin/pytest,pytest)

FINGER        ?= middle
NOTE_thumb    := C4
NOTE_index    := D4
NOTE_middle   := E4
NOTE_ring     := F4
NOTE_little   := G4

TRAJ          := data/trajectories
T2NAME        := task2_press_$(FINGER)_$(NOTE_$(FINGER))
FILE          ?= $(TRAJ)/$(T2NAME).npz

export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)

# ------------------------------------------------------------------ help
.PHONY: help setup setup-sound docs docs-view docs-watch docs-debug docs-clean docs-purge clean reset

help:
	@awk 'BEGIN {FS = ":.*## "} \
	  /^##@ / {printf "\n\033[1;36m%s\033[0m\n", substr($$0, 5)} \
	  /^[a-zA-Z0-9_.-]+:.*## / {printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
		@echo "Variabili principali:"
		@echo "  PY=$(PY)  TASK=$(TASK)  FINGER=$(FINGER)  HAND=$(HAND)  FILE=$(FILE)"
		@echo "  FPS=$(FPS)  STEP=$(STEP)  VIEWS=$(VIEWS)  DPI=$(DPI)  TMIN=$(TMIN)  TMAX=$(TMAX)"
		@echo "  NO_AUDIO=$(NO_AUDIO)  NO_TRACE=$(NO_TRACE)  NO_VARIANTS=$(NO_VARIANTS)  WIN=$(WIN)"

##@ Ambiente
setup: ## crea .venv e installa le dipendenze Python
	python3 -m venv $(VENV) --system-site-packages
	$(VENV)/bin/pip install numpy scipy pyyaml matplotlib pytest catkin_pkg empy lark

setup-sound: ## installa sounddevice (su Linux serve: sudo apt install libportaudio2)
	$(VENV)/bin/pip install sounddevice

# ------------------------------------------------------------------ moduli inclusi
include mk/python.mk
include mk/gazebo.mk

##@ Relazione LaTeX (delega a docs/Makefile)
docs: ## compila la relazione PDF in docs/
	@$(MAKE) -C docs

docs-view: ## apre il PDF della relazione
	@$(MAKE) -C docs view

docs-watch: ## ricompila automaticamente la relazione a ogni salvataggio
	@$(MAKE) -C docs watch

docs-debug: ## compila la relazione in modalita' debug interattiva
	@$(MAKE) -C docs debug

docs-clean: ## pulisce i file temporanei LaTeX (cartella .build)
	@$(MAKE) -C docs clean

docs-purge: ## pulizia profonda di docs/ (mantiene solo main.tex e Makefile)
	@$(MAKE) -C docs purge

##@ Pulizia globale
clean: docs-clean gz-clean-gen gz-clean-ws ## rimuove tutti i file di build, log, cache, .venv e artefatti Gazebo/ROS 2 (preserva output in data/ e docs/images/)
	@rm -rf build $(VENV) .pytest_cache .mypy_cache .ruff_cache bag_*
	@rm -f *.log docs/*.log gazebo/*.log
	@find . -path './.git' -prune -o \( -name __pycache__ -o -name '*.egg-info' \) -type d -exec rm -rf {} + 2>/dev/null || true
	@find . -path './.git' -prune -o \( -name '*.pyc' -o -name '*.pyo' \) -type f -delete 2>/dev/null || true
	@echo "Pulizia completata: build, log, cache, .venv, docs/.build e build Gazebo/ROS 2 rimossi."

reset: clean ## riporta il repository allo stato iniziale di GitHub (nessun output, solo codice sorgente e asset statici)
	@rm -rf data/trajectories data/audio data/dynamics docs/videos
	@rm -f data/*.json data/*.pkl $(SOUND_OUT)
	@rm -rf docs/images/analysis docs/images/control docs/images/dynamics \
	        docs/images/hand docs/images/kinematics docs/images/task5_rigid \
	        docs/images/tasks docs/images/workspace
	@rm -f "docs/Relazione RoboLiszt MAGGIO Francesco.pdf"
	@echo "Repository ripristinato allo stato iniziale: rimangono solo codice sorgente, sorgenti LaTeX e docs/images/public/."