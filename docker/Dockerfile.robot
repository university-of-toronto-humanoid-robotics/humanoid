# The robot's image: only what runs on the G1's Jetson (sensors, FAST-LIO, the elevation map, the walking controller,
# the navigator, foxglove_bridge). Build it ON the Jetson (arm64), not on a PC:
#   cd ~/humanoid/docker && docker compose -f compose.robot.yaml build
# No desktop, RViz, MuJoCo or training: watch from a laptop with Foxglove (foxglove:=true) or RViz on Ubuntu.
#
# The elevation map runs on the Jetson's GPU with the Jetson's own CUDA: the NVIDIA container runtime
# (compose.robot.yaml: runtime nvidia) mounts it from JetPack. CuPy has to match its major version:
#   JetPack 6 (cat /etc/nv_tegra_release says R36): CUDA 12 -> CUPY=cupy-cuda12x (the default)
#   JetPack 5 (R35):                                 CUDA 11 -> CUPY=cupy-cuda11x
FROM ros:jazzy-ros-base

ARG CUPY=cupy-cuda12x

# Build tools, the G1's DDS, and the ROS packages our launch files start.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential python3-pip python3-colcon-common-extensions tmux \
    ros-jazzy-rmw-cyclonedds-cpp \
    ros-jazzy-pcl-ros libpcl-dev libeigen3-dev libapr1-dev libaprutil1-dev \
    ros-jazzy-robot-state-publisher ros-jazzy-xacro ros-jazzy-tf-transformations \
    ros-jazzy-grid-map-msgs ros-jazzy-realsense2-camera ros-jazzy-image-transport-plugins \
    ros-jazzy-foxglove-bridge ros-jazzy-rosbag2-storage-mcap \
    python3-scipy python3-shapely python3-ruamel.yaml python3-opencv \
    && rm -rf /var/lib/apt/lists/*

# Livox-SDK2, linked by livox_ros_driver2 (same commit as the dev image).
ARG LIVOX_SDK2_COMMIT=c0796f04c143143899c87a773d9f6b7136453c0b
RUN git clone https://github.com/Livox-SDK/Livox-SDK2.git /tmp/Livox-SDK2 \
    && git -C /tmp/Livox-SDK2 checkout ${LIVOX_SDK2_COMMIT} \
    && cmake -S /tmp/Livox-SDK2 -B /tmp/Livox-SDK2/build -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    && cmake --build /tmp/Livox-SDK2/build -j \
    && cmake --install /tmp/Livox-SDK2/build \
    && rm -rf /tmp/Livox-SDK2

# CPU torch, only to read the walking policy's checkpoint; CuPy for the elevation map (no CUDA libraries of its own:
# they come from JetPack). CuPy below 14: 14 pulls numpy 2, which breaks Ubuntu's scipy.
RUN pip install --break-system-packages --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 \
    && pip install --break-system-packages --no-cache-dir "${CUPY}==13.6.0" simple-parsing==0.1.9
ENV CUDA_PATH=/usr/local/cuda
# JetPack's CUDA (/usr/local/cuda) and its GPU driver library libcuda (/usr/lib/aarch64-linux-gnu/tegra, a Jetson-only
# folder), both mounted from the Jetson by the NVIDIA runtime.
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/targets/aarch64-linux/lib:/usr/lib/aarch64-linux-gnu/tegra

# The G1 speaks CycloneDDS on domain 0 (compose.robot.yaml sets both).
RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc \
    && echo "[ -f /workspaces/humanoid/ros2_ws/install/setup.bash ] && source /workspaces/humanoid/ros2_ws/install/setup.bash" >> /root/.bashrc
WORKDIR /workspaces/humanoid
