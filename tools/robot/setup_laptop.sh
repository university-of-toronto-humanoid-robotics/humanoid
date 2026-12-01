#!/usr/bin/env bash
# [NEW] One-time setup of a Linux laptop (Ubuntu 22.04 or 24.04, x86_64) for testing on the real G1 over ethernet:
#   option A  Unitree's own controller, g1_ctrl, running Unitree's policy.onnx (needs unitree_sdk2, built here)
#   option B  our ROS 2 stack in Docker running our .pt checkpoint (docker/compose.robot.yaml, no GPU needed)
#
# Needs internet, sudo, git and Docker Engine (README "Ubuntu (Docker)"; your user in the docker group).
# Run from the repo root:   bash tools/robot/setup_laptop.sh
# Safe to run again: finished steps are skipped or redone quickly.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
SDK_DIR="${SDK_DIR:-$HOME/unitree_sdk2}"
G1_DEPLOY="$REPO/training/unitree_rl_mjlab/deploy/robots/g1"

step() { printf '\n=== %s\n' "$*"; }

step "Checks"
[ "$(uname -m)" = x86_64 ] || { echo "This script expects an x86_64 laptop."; exit 1; }
command -v docker >/dev/null || { echo "Install Docker Engine first (README, 'Ubuntu (Docker)')."; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker isn't usable by $USER: add yourself to the docker group and log in again."; exit 1; }

step "Unitree's code (git submodule training/unitree_rl_mjlab)"
git -C "$REPO" submodule update --init training/unitree_rl_mjlab

step "Build tools and libraries for g1_ctrl (apt)"
sudo apt-get update
sudo apt-get install -y build-essential cmake git libyaml-cpp-dev libeigen3-dev libboost-program-options-dev \
    libfmt-dev libspdlog-dev zlib1g-dev

step "unitree_sdk2 (installs to /usr/local, with its own CycloneDDS)"
[ -d "$SDK_DIR" ] || git clone https://github.com/unitreerobotics/unitree_sdk2.git "$SDK_DIR"
cmake -S "$SDK_DIR" -B "$SDK_DIR/build"
cmake --build "$SDK_DIR/build" -j"$(nproc)"
sudo cmake --install "$SDK_DIR/build"
sudo ldconfig

step "Option A: g1_ctrl"
cmake -S "$G1_DEPLOY" -B "$G1_DEPLOY/build"
cmake --build "$G1_DEPLOY/build" -j"$(nproc)"
ls -l "$G1_DEPLOY/build/g1_ctrl"

step "Option B: our Docker image and workspace"
export G1_IFACE="${G1_IFACE:-lo}"   # only to start the container here; set the real port at the robot
COMPOSE=(docker compose -f "$REPO/docker/compose.robot.yaml")
"${COMPOSE[@]}" build
"${COMPOSE[@]}" up -d
"${COMPOSE[@]}" exec -T dev bash -lc \
    'source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --symlink-install'
"${COMPOSE[@]}" down

step "Done"
cat <<EOF
Option A:  cd $G1_DEPLOY/build && ./g1_ctrl --network=<port>
Option B:  G1_IFACE=<port> docker compose -f docker/compose.robot.yaml up -d
           then inside: ros2 launch teleop robot_test.launch.py
<port> is the ethernet port to the robot, from: ip a
EOF
