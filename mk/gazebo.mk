##@ Gazebo / ROS 2
ROS_DISTRO    ?= jazzy
ROS_WS        ?= $(HOME)/ros2_ws
PKG           := roboliszt_gazebo
PROFILE       ?= pp
RTF           ?= 1.0
RATE          ?= 100
SOUND         ?= 0
SOUND_BACKEND ?= sounddevice
SOUND_OUT     ?= piano_session.wav

PYENV     := if [ -f $(VENV)/bin/activate ]; then source $(VENV)/bin/activate; fi
ROS_BASE  := source /opt/ros/$(ROS_DISTRO)/setup.bash
ROS_RUN   := $(ROS_BASE) && source $(ROS_WS)/install/setup.bash && export ROBOLISZT_ROOT=$(CURDIR)
SOUND_ARG := $(if $(filter 1 true yes,$(SOUND)),true,false)

gz_runner = $(PYENV); $(ROS_RUN) && ros2 run $(PKG) task_runner $(1) --rate $(RATE)

.PHONY: gz-link gz-assets gz-verify gz-check-urdf gz-build gz-clean-ws gz-rebuild gz-clean-gen \
        gz-sim gz-sim-effort gz-task5 gz-task gz-task1 gz-task2 gz-task3 gz-task3-roll gz-task4 \
        gz-controllers gz-topics gz-record gz-kill

# ------------------------------------------------------------------ asset e build
gz-link: ## collega gazebo/ nel workspace ROS 2 (una volta sola)
	mkdir -p $(ROS_WS)/src
	ln -sfn $(CURDIR)/gazebo $(ROS_WS)/src/$(PKG)

gz-assets: ## rigenera URDF, mondo, mesh, controllers da robot.yaml (RTF=0.25 per Task 5)
	@$(PY) gazebo/generate.py --rtf $(RTF)

gz-verify: ## verifica indipendente URDF vs modello DH
	@$(PY) gazebo/verify_urdf.py

gz-check-urdf: ## check_urdf + gz sdf -k su URDF e mondo (richiede ROS 2)
	$(ROS_BASE) && check_urdf gazebo/urdf/roboliszt.urdf && gz sdf -k gazebo/worlds/piano.sdf

gz-build: gz-link gz-assets gz-verify ## rigenera asset e compila il pacchetto ROS 2
	$(PYENV); $(ROS_BASE) && cd $(ROS_WS) && colcon build --packages-select $(PKG) --symlink-install

gz-clean-ws: ## cancella build/install/log del pacchetto nel workspace ROS 2
	rm -rf $(ROS_WS)/build/$(PKG) $(ROS_WS)/install/$(PKG) $(ROS_WS)/log

gz-rebuild: gz-clean-ws gz-build ## ricompila il pacchetto ROS 2 da zero

gz-clean-gen: ## cancella i file generati da gazebo/generate.py
	rm -f gazebo/urdf/*.urdf gazebo/worlds/piano.sdf gazebo/config/controllers*.yaml gazebo/meshes/*.obj

# ------------------------------------------------------------------ simulazione (terminale 1)
gz-sim: ## avvia Gazebo in modalita' posizione, Task 1-4 (SOUND=1 per audio)
	$(PYENV); $(ROS_RUN) && ros2 launch $(PKG) roboliszt.launch.py sound:=$(SOUND_ARG) sound_backend:=$(SOUND_BACKEND) sound_out:=$(SOUND_OUT)

gz-sim-effort: ## avvia Gazebo in modalita' effort (senza avviare il tocco)
	$(PYENV); $(ROS_RUN) && ros2 launch $(PKG) roboliszt.launch.py mode:=effort sound:=$(SOUND_ARG) sound_backend:=$(SOUND_BACKEND) sound_out:=$(SOUND_OUT)

gz-task5: ## Task 5 completo in Gazebo (RTF=0.25, FINGER=..., PROFILE=pp|mf|ff)
	$(MAKE) gz-build RTF=0.25
	$(PYENV); $(ROS_RUN) && ros2 launch $(PKG) roboliszt.launch.py mode:=effort touch:=true finger:=$(FINGER) profile:=$(PROFILE) sound:=$(SOUND_ARG) sound_backend:=$(SOUND_BACKEND) sound_out:=$(SOUND_OUT)

# ------------------------------------------------------------------ invio traiettorie (terminale 2)
$(TRAJ)/%.npz:
	@$(PY) scripts/run_tasks.py

gz-task: ## invia una traiettoria a Gazebo: make gz-task FILE=data/trajectories/xxx.npz
	$(call gz_runner,$(FILE))

gz-task1: $(TRAJ)/task1_wave.npz ## Gazebo Task 1: saluto
	$(call gz_runner,$<)

gz-task2: $(TRAJ)/$(T2NAME).npz ## Gazebo Task 2: tasto singolo (FINGER=thumb|index|middle|ring|little)
	$(call gz_runner,$<)

gz-task3: $(TRAJ)/task3_chord_C4E4G4.npz ## Gazebo Task 3: accordo C-E-G
	$(call gz_runner,$<)

gz-task3-roll: $(TRAJ)/task3_chord_C4E4G4_roll.npz ## Gazebo Task 3: accordo arpeggiato
	$(call gz_runner,$<)

gz-task4: $(TRAJ)/task4_octave_jump_7.npz ## Gazebo Task 4: salto d'ottava
	$(call gz_runner,$<)

# ------------------------------------------------------------------ diagnostica
gz-controllers: ## elenca i controller ROS 2 attivi
	$(ROS_RUN) && ros2 control list_controllers

gz-topics: ## controlla frequenza /joint_states e stato dei tasti
	$(ROS_RUN) && (timeout 5 ros2 topic hz /joint_states; ros2 topic echo /world/piano_world/model/piano/joint_state --once)

gz-record: ## registra un rosbag in bag_<ora> (Ctrl-C per fermare)
	$(ROS_RUN) && ros2 bag record -o bag_$$(date +%H%M%S) /joint_states /world/piano_world/model/piano/joint_state

gz-kill: ## chiude forzatamente Gazebo e i nodi ROS 2 rimasti attivi
	-pkill -f "gz sim"; pkill -f parameter_bridge; pkill -f robot_state_publisher; pkill -f ros2_control_node; pkill -f piano_sound_node; pkill -f task5_touch_node; true