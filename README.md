# humanoid

Our software for the Unitree G1 humanoid: walking policies (trained in simulation), perception, navigation and
teleoperation, all in ROS 2 Jazzy, with a MuJoCo sim that stands in for the robot.

| You want to | Go to |
|---|---|
| Run the stack in the sim | [ros2_ws/src/README.md](ros2_ws/src/README.md) |
| Run it on the real robot | [docs/robot.md](docs/robot.md) |
| Train or evaluate walking policies | [training/README.md](training/README.md) |
| Drive the robot (keyboard, PS4, operator console) | [ros2_ws/src/teleop/README.md](ros2_ws/src/teleop/README.md) |
| Contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Layout

```
ros2_ws/src/     the ROS 2 packages: bringup (launch files), policy, perception, navigation, teleop, bridge (sim)
sim/             MuJoCo scenes and test scenarios; competition/ is the course, built from the organizers' CAD
description/     the G1's URDF and MuJoCo model
training/        RL training (Unitree's code as a submodule) and our trained models
docker/          the environment: dev image (PCs), robot image (the G1's Jetson)
docs/            the robot guide, test-day logs, design decisions, the team description paper
tools/           course building from the CAD, CI scripts
```

## Set up

Everything runs in the same Docker image (ROS 2 Jazzy, MuJoCo, the perception dependencies). Clone with
`git clone --recursive`, then:

- **Windows / macOS:** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows: Settings →
  Resources → WSL Integration → enable Ubuntu 24.04). Then either open the repo in VS Code → **Reopen in Container**,
  or from the repo folder (`<os>` = `windows` or `mac`):
  ```bash
  docker compose -f docker/compose.<os>.yaml up -d --build   # start
  docker compose -f docker/compose.<os>.yaml exec dev bash   # a shell (repeat for more)
  docker compose -f docker/compose.<os>.yaml down            # stop
  ```
  Windows opens GUI windows on the desktop; Mac at <http://localhost:8080/vnc.html>. No elevation map on a Mac
  (it needs an NVIDIA GPU).
- **Linux (any Ubuntu) with an NVIDIA GPU:** install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/)
  and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
  `sudo usermod -aG docker $USER`, log in again; check with `docker run --rm --gpus all ubuntu nvidia-smi`. Then as
  above with `<os>` = `linux`, and `xhost +SI:localuser:root` once per login for GUI windows. The container keeps
  ROS to this PC (domain 42); [docs/robot.md](docs/robot.md) shows how to reach the robot. Needs ~25 GB of disk.
- **Native Ubuntu 24.04** (no Docker): install ROS 2 Jazzy (`ros-jazzy-desktop`) and what `docker/Dockerfile`
  installs. The parts beyond ROS:
  ```bash
  pip install --break-system-packages mujoco==3.14.0
  sudo apt install ros-jazzy-pcl-ros libapr1-dev libaprutil1-dev ros-jazzy-rmw-cyclonedds-cpp \
    ros-jazzy-grid-map-msgs ros-jazzy-grid-map-rviz-plugin ros-jazzy-tf-transformations \
    python3-shapely python3-ruamel.yaml python3-opencv ros-jazzy-foxglove-bridge
  # Livox-SDK2 (for the LiDAR driver)
  git clone https://github.com/Livox-SDK/Livox-SDK2.git /tmp/Livox-SDK2 && cd /tmp/Livox-SDK2
  git checkout c0796f04c143143899c87a773d9f6b7136453c0b
  cmake -B build -DCMAKE_POSITION_INDEPENDENT_CODE=ON && cmake --build build -j && sudo cmake --install build
  # the elevation map (NVIDIA GPU); CuPy below 14, whose numpy 2 breaks Ubuntu's scipy
  pip install --user --break-system-packages cupy-cuda12x==13.6.0 nvidia-cuda-nvrtc-cu12==12.8.93 \
    nvidia-cuda-runtime-cu12==12.8.90 simple-parsing==0.1.9
  echo 'export LD_LIBRARY_PATH="$HOME/.local/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:$HOME/.local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH"' >> ~/.bashrc
  ```
  The sims also need `mujoco-lidar==0.3.5`, `warp-lang==1.12.0` and CPU `torch`: see `docker/Dockerfile`. Native
  Apple Silicon: [docs/native-macos.md](docs/native-macos.md).

## First run

```bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch bringup g1.launch.py          # the sim: the G1 walks a loop in a room, with RViz and the MuJoCo viewer
```
