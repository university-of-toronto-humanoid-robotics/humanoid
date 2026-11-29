# G1 head camera mount alignment

## Angle to reproduce

| Setting | Downward pitch | Radians | Source |
| --- | ---: | ---: | --- |
| Current model default | 47.6° | 0.8307767239493009 | Fixed `d435_joint` in `description/g1/g1_29dof_rev_1_0.urdf` |
| Preferred angle from the training viewer slider | **65°** | **1.1344640137963142** | Chosen by visual inspection of the original 96×96 depth view |

Both numbers describe the **camera's center viewing axis relative to `torso_link`**, not the angle of the visible head mesh or the camera's pitch relative to the world floor. In the neutral torso frame, +X points forward, +Y left, and +Z up. A positive pitch here rotates the viewing axis about torso +Y, from forward (+X) toward down (−Z). Thus 65° means the camera looks 65° below torso forward; it is 17.4° farther down than the current default. The world-relative angle changes as the torso leans.

The current camera origin in the model, expressed in `torso_link`, is **(x, y, z) = (0.0576235, 0.01753, 0.42987) m**. This is the existing URDF transform, not a new measurement of the physical mount. If the real bracket changes position while changing its angle, measure and update the translation too.

## Keep simulation and hardware aligned

- **Training MuJoCo viewer:** `training/g1_comp/camera.py` defines the default camera pose. The `Camera pitch (degrees down)` slider in `training/scripts/play_student_rpl.py` changes the simulated camera orientation for that viewer session; it does not move the head mesh or a robot joint. `G1_FPV_PITCH=65` before the play command starts that preview at 65°. Otherwise it starts at the 47.6° default.
- **ROS-side MuJoCo:** `ros2_ws/src/bridge/bridge/head_camera.py` has its own `PITCH` constant, currently 0.8307767239493009 rad. It renders the ROS camera at the torso-relative pose above. Its setting does **not** follow the training viewer slider or `G1_FPV_PITCH`.
- **Robot TF and physical mount:** `description/g1/g1_29dof_rev_1_0.urdf` defines the fixed `torso_link → d435_link` transform with `rpy="0 0.8307767239493009 0"`. The ROS camera publishes an optical frame downstream of `d435_link`. On the physical 29-DoF G1 model, `head_joint` and `d435_joint` are fixed in this URDF. The slider therefore represents a change to the camera mount/calibration, not a motor command. Confirm the actual hardware's camera-to-torso transform and optical-axis calibration before setting the physical bracket to the simulated 65° reference.

When the physical mounting angle is chosen, update **both** the ROS-side MuJoCo `PITCH` and the URDF `d435_joint` pitch to the measured value (65° = 1.1344640137963142 rad if it matches the desired view). Update the training camera default as well if 65° becomes the project default. Check the resulting TF against the real camera optical frame; its axis convention is +Z forward, +X right, +Y down. Keep camera intrinsics and image dimensions calibrated separately from the mount angle.

The training preview and depth student currently use a 64×64 depth image with a 42° × 42° view. The image is sampled at lower resolution without changing the camera field of view. The ROS-side MuJoCo `head_camera.py` currently publishes a 640×360 **color** image and camera info. Matching the mount pitch alone does not make those image streams identical.
