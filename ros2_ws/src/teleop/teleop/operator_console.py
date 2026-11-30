"""The operator console: one window with everything the operator knows during a trial.

  ros2 launch teleop console.launch.py              # the console, the controller driver and gamepad_teleop
  ros2 run teleop operator_console                  # the console alone

It shows (see console_state.py for the rules):
  the head camera, with banners over it: ROBOT LINK LOST, FALLEN, MOTORS LIMP, CAMERA STALE, autonomy mismatches
  lights: robot link, camera, controller, localizer, navigator, walking
  the declared autonomy level (teleop / supervised / full), which it publishes on /g1/autonomy_mode
  the trial timer, the event log (also written to a file), and command vs actual speed

It doesn't drive: the sticks stay in gamepad_teleop, so driving doesn't depend on this window. Its buttons only
ask the robot: start or stop the navigator, the sim's reset, and (once walk_controller has them, see
docs/decisions/policy-manager.md) policy switching. It publishes /operator/heartbeat 5 times a second.

Parameters:
  camera        the compressed camera topic (default /g1/head_camera/color/image_raw/compressed)
  competition   true hides sim-only controls (the reset) (default false)
  log_dir       where the event log goes (default: ros2_ws/log/operator, or ~/.ros/operator_logs)
"""
from __future__ import annotations

import signal
import sys
import threading
import time
from pathlib import Path

from teleop.console_state import BAD, LEVELS, OFF, OK, WARN, ConsoleState, format_time

COLORS = {OK: '#2ecc71', WARN: '#f39c12', BAD: '#e74c3c', OFF: '#7f8c8d'}
BANNER_COLORS = {'alert': (231, 76, 60), 'warn': (243, 156, 18)}
TRIAL_LENGTH = 15 * 60   # s: the rules say about 10-20 minutes per trial; the timer turns orange past this
HEARTBEAT_HZ = 5.0

STYLE = """
QWidget { background: #1e1f22; color: #e8e8e8; font-size: 15px; }
QGroupBox { border: 1px solid #3a3b3f; border-radius: 6px; margin-top: 14px; padding: 6px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
QPushButton { background: #2d2f34; border: 1px solid #4a4c52; border-radius: 5px; padding: 6px 10px; }
QPushButton:hover { background: #383a40; }
QPushButton:disabled { color: #666; border-color: #333; }
QComboBox { background: #2d2f34; border: 1px solid #4a4c52; border-radius: 5px; padding: 4px 8px; font-weight: bold; }
QListWidget { background: #17181a; border: 1px solid #3a3b3f; font-size: 13px; }
"""


def default_log_dir():
    for parent in Path(__file__).resolve().parents:
        if parent.name == 'ros2_ws':
            return parent / 'log' / 'operator'
    return Path.home() / '.ros' / 'operator_logs'


class ConsoleRos:
    """The console's ROS side: what it hears from the robot, what it sends. Callbacks run on the executor thread."""

    SERVICES = {
        'navigator_start': ('/navigator/start', 'trigger'),
        'navigator_stop': ('/navigator/stop', 'trigger'),
        'sim_reset': ('/sim/respawn', 'trigger'),
        'use_walk': ('/walk_controller/use_walk', 'trigger'),
        'use_recover': ('/walk_controller/use_recover', 'trigger'),
        'auto_recover': ('/walk_controller/auto_recover', 'setbool'),
    }

    def __init__(self, node, state: ConsoleState, camera_topic: str):
        import cv2
        import numpy as np
        from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage, Joy
        from std_msgs.msg import Float32, Header, String
        from std_srvs.srv import SetBool, Trigger

        self.node, self.state = node, state
        self.frame = None   # the newest camera image, RGB, as a numpy array
        self.String, self.Header = String, Header
        self.types = {'trigger': Trigger, 'setbool': SetBool}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        def on_image(msg):
            image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                self.frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                state.on_frame()

        # Best effort with a queue of 1: on a weak link, old frames are dropped instead of arriving late.
        node.create_subscription(CompressedImage, camera_topic, on_image, qos_profile_sensor_data)
        node.create_subscription(
            TwistStamped, '/g1/velocity',
            lambda m: state.on_status(velocity=(m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)), 10)
        node.create_subscription(Float32, '/g1/tilt', lambda m: state.on_status(tilt=m.data), 10)
        node.create_subscription(String, '/walk_controller/state', lambda m: state.on_controller(m.data), latched)
        node.create_subscription(String, '/walk_controller/policy', lambda m: state.on_policy(m.data), latched)
        node.create_subscription(String, '/navigator/state', lambda m: state.on_navigator(m.data), latched)
        node.create_subscription(PoseStamped, '/localizer/pose', lambda m: state.on_pose(), 10)
        node.create_subscription(Joy, '/joy', lambda m: state.on_joy(), qos_profile_sensor_data)
        node.create_subscription(String, '/operator/input_state', lambda m: state.on_input_state(m.data), 10)
        node.create_subscription(
            Twist, '/cmd_vel/teleop',
            lambda m: state.on_command((m.linear.x, m.linear.y, m.angular.z)), 10)

        self.mode_pub = node.create_publisher(String, '/g1/autonomy_mode', latched)
        self.heartbeat_pub = node.create_publisher(Header, '/operator/heartbeat', 10)
        node.create_timer(1.0 / HEARTBEAT_HZ, self.heartbeat)
        self.clients = {name: node.create_client(self.types[kind], topic)
                        for name, (topic, kind) in self.SERVICES.items()}
        self.declare(state.declared)

    def declare(self, level):
        self.state.declare(level)
        self.mode_pub.publish(self.String(data=level))

    def heartbeat(self):
        msg = self.Header(frame_id=self.state.declared)
        msg.stamp = self.node.get_clock().now().to_msg()
        self.heartbeat_pub.publish(msg)

    def available(self, name):
        return self.clients[name].service_is_ready()

    def call(self, name, label, data=None):
        """Call a service without waiting; its answer goes to the event log."""
        topic, kind = self.SERVICES[name]
        if not self.available(name):
            self.state.log(f'{label}: {topic} is not available', 'warn')
            return
        request = self.types[kind].Request()
        if data is not None:
            request.data = data
        self.state.log(f'{label}: requested')

        def done(future):
            result = future.result()
            if result is None:
                self.state.log(f'{label}: no answer', 'warn')
            else:
                text = f'{label}: ' + ('ok' if result.success else 'refused') + (f' ({result.message})' if result.message else '')
                self.state.log(text, 'info' if result.success else 'warn')

        self.clients[name].call_async(request).add_done_callback(done)


def build_window(state: ConsoleState, ros: ConsoleRos, competition: bool, log_path: Path):
    from python_qt_binding.QtCore import QRectF, Qt
    from python_qt_binding.QtGui import QColor, QFont, QImage, QPainter
    from python_qt_binding.QtWidgets import (
        QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
        QSizePolicy, QVBoxLayout, QWidget)

    class CameraView(QWidget):
        """The head camera, scaled to fit, with the banners over it."""

        def __init__(self):
            super().__init__()
            self.setMinimumSize(480, 270)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        def paintEvent(self, _):
            painter = QPainter(self)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.fillRect(self.rect(), QColor('#000000'))
            frame = ros.frame
            if frame is not None:
                h, w = frame.shape[:2]
                image = QImage(frame.data, w, h, 3 * w, QImage.Format_RGB888)
                scale = min(self.width() / w, self.height() / h)
                target = QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2, w * scale, h * scale)
                painter.drawImage(target, image)
            else:
                painter.setPen(QColor('#888888'))
                painter.setFont(QFont('Sans', 18))
                painter.drawText(self.rect(), Qt.AlignCenter, 'No camera yet')
            # Banners, most serious first.
            painter.setFont(QFont('Sans', 20, QFont.Bold))
            y = 12
            for text, level in state.banners():
                r, g, b = BANNER_COLORS[level]
                box = QRectF(12, y, self.width() - 24, 44)
                painter.fillRect(box, QColor(r, g, b, 215))
                painter.setPen(QColor('#ffffff'))
                painter.drawText(box, Qt.AlignCenter, text)
                y += 52
            # How old the picture is: frozen video must never look live.
            age = state.age(state.frame_at)
            if age is not None:
                painter.setFont(QFont('Monospace', 12))
                painter.setPen(QColor('#ffffff'))
                painter.drawText(14, self.height() - 14, f'image {age:4.2f} s old')

    window = QWidget()
    window.setWindowTitle('G1 operator console' + ('  [COMPETITION]' if competition else '  [practice]'))
    window.setStyleSheet(STYLE)
    window.setMinimumSize(1100, 650)

    # --- top bar: autonomy, timer, lights ---
    autonomy = QComboBox()
    for level in LEVELS:
        autonomy.addItem(f'Declared: {level.upper()}', level)
    autonomy.setMinimumWidth(240)

    def on_autonomy(index):
        level = autonomy.itemData(index)
        if level == state.declared:
            return
        if level == 'full':
            answer = QMessageBox.question(
                window, 'Full autonomy',
                'Full autonomy means no input from the operator until the end. Any stick, button or console '
                'command breaks it. Declare FULL?')
            if answer != QMessageBox.Yes:
                autonomy.blockSignals(True)
                autonomy.setCurrentIndex(LEVELS.index(state.declared))
                autonomy.blockSignals(False)
                return
        ros.declare(level)

    autonomy.currentIndexChanged.connect(on_autonomy)

    timer_label = QLabel('00:00')
    timer_label.setFont(QFont('Monospace', 22, QFont.Bold))
    start_btn, pause_btn, reset_btn = QPushButton('Start'), QPushButton('Pause'), QPushButton('Reset')
    start_btn.clicked.connect(state.trial_start)
    pause_btn.clicked.connect(state.trial_pause)
    reset_btn.clicked.connect(state.trial_reset)

    light_labels = {}
    lights_box = QHBoxLayout()
    for name in state.lights():
        label = QLabel()
        label.setTextFormat(Qt.RichText)
        light_labels[name] = label
        lights_box.addWidget(label)

    top = QHBoxLayout()
    top.addWidget(autonomy)
    top.addSpacing(20)
    top.addWidget(QLabel('Trial'))
    top.addWidget(timer_label)
    for button in (start_btn, pause_btn, reset_btn):
        top.addWidget(button)
    top.addStretch(1)
    top.addLayout(lights_box)

    # --- right column: robot, navigator, sim, events ---
    robot_box = QGroupBox('Robot')
    robot_grid = QGridLayout(robot_box)
    controller_label, policy_label = QLabel('-'), QLabel('-')
    controller_label.setFont(QFont('Sans', 16, QFont.Bold))
    walk_btn, recover_btn = QPushButton('Use walking policy'), QPushButton('Use recovery policy')
    auto_recover = QCheckBox('Auto-recover on falls')
    walk_btn.clicked.connect(lambda: ros.call('use_walk', 'use walking policy'))
    recover_btn.clicked.connect(lambda: ros.call('use_recover', 'use recovery policy'))
    auto_recover.clicked.connect(lambda checked: ros.call('auto_recover', 'auto-recover ' + ('on' if checked else 'off'),
                                                          data=bool(checked)))
    robot_grid.addWidget(QLabel('State'), 0, 0)
    robot_grid.addWidget(controller_label, 0, 1)
    robot_grid.addWidget(QLabel('Policy'), 1, 0)
    robot_grid.addWidget(policy_label, 1, 1)
    robot_grid.addWidget(walk_btn, 2, 0)
    robot_grid.addWidget(recover_btn, 2, 1)
    robot_grid.addWidget(auto_recover, 3, 0, 1, 2)

    nav_box = QGroupBox('Navigator (supervised driving)')
    nav_grid = QGridLayout(nav_box)
    nav_label = QLabel('-')
    nav_label.setFont(QFont('Sans', 16, QFont.Bold))
    nav_start, nav_stop = QPushButton('Start route'), QPushButton('Stop')
    nav_start.clicked.connect(lambda: ros.call('navigator_start', 'start route'))
    nav_stop.clicked.connect(lambda: ros.call('navigator_stop', 'stop navigator'))
    nav_grid.addWidget(QLabel('State'), 0, 0)
    nav_grid.addWidget(nav_label, 0, 1)
    nav_grid.addWidget(nav_start, 1, 0)
    nav_grid.addWidget(nav_stop, 1, 1)

    sim_box = QGroupBox('Sim only')
    sim_layout = QVBoxLayout(sim_box)
    sim_reset = QPushButton('Reset fallen robot (gantry)')
    sim_reset.clicked.connect(lambda: ros.call('sim_reset', 'sim reset'))
    sim_layout.addWidget(sim_reset)
    sim_box.setVisible(not competition)

    events = QListWidget()
    events.setWordWrap(True)
    events.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    events_box = QGroupBox('Events')
    QVBoxLayout(events_box).addWidget(events)

    right = QVBoxLayout()
    for box in (robot_box, nav_box, sim_box):
        right.addWidget(box)
    right.addWidget(events_box, 1)
    right_widget = QWidget()
    right_widget.setLayout(right)
    right_widget.setFixedWidth(400)

    camera = CameraView()
    middle = QHBoxLayout()
    middle.addWidget(camera, 1)
    middle.addWidget(right_widget)

    # --- bottom: command vs actual ---
    status = QLabel()
    status.setFont(QFont('Monospace', 13))

    layout = QVBoxLayout(window)
    layout.addLayout(top)
    layout.addLayout(middle, 1)
    layout.addWidget(status)

    log_file = open(log_path, 'a', buffering=1)
    log_file.write(f'# operator console started {time.strftime("%Y-%m-%d %H:%M:%S")}, '
                   f'{"competition" if competition else "practice"} mode\n')
    shown = {'events': 0}
    event_colors = {'info': '#d0d0d0', 'warn': COLORS[WARN], 'alert': COLORS[BAD]}

    def refresh():
        state.update()
        # Event log: the list (newest on top) and the file.
        new, shown['events'] = state.take_events(shown['events'])
        for event in new:
            stamp = time.strftime('%H:%M:%S', time.localtime(event.wall))
            item = QListWidgetItem(f'{stamp}  {event.text}')
            item.setForeground(QColor(event_colors[event.level]))
            events.insertItem(0, item)
            log_file.write(f'{stamp}\t{event.level}\t{event.text}\n')
        while events.count() > 300:
            events.takeItem(events.count() - 1)

        elapsed = state.trial_elapsed()
        timer_label.setText(format_time(elapsed))
        timer_label.setStyleSheet(f'color: {COLORS[WARN] if elapsed > TRIAL_LENGTH else "#e8e8e8"};')

        for name, (level, detail) in state.lights().items():
            light_labels[name].setText(
                f'<span style="color:{COLORS[level]}; font-size:20px">●</span> <b>{name}</b> '
                f'<span style="color:#aaa; font-size:12px">{detail}</span>&nbsp;&nbsp;')

        controller_label.setText(state.controller or 'not running')
        policy_label.setText(state.policy or 'one policy (no switching yet)')
        nav_label.setText(state.navigator or 'not running')
        walk_btn.setEnabled(ros.available('use_walk'))
        recover_btn.setEnabled(ros.available('use_recover'))
        auto_recover.setEnabled(ros.available('auto_recover'))
        nav_start.setEnabled(ros.available('navigator_start'))
        nav_stop.setEnabled(ros.available('navigator_stop'))
        sim_reset.setEnabled(ros.available('sim_reset'))

        (cx, cy, cw), (vx, vy, vw) = state.command, state.velocity
        status.setText(f'cmd  x {cx:+.2f}  y {cy:+.2f}  turn {cw:+.2f}   |   actual  x {vx:+.2f}  y {vy:+.2f}  '
                       f'turn {vw:+.2f}   |   tilt {state.tilt:4.1f}°   |   controller: {state.input_state or "-"}')
        camera.update()

    window.refresh = refresh
    window.log_file = log_file
    return window


def main():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from python_qt_binding.QtCore import QTimer
    from python_qt_binding.QtWidgets import QApplication

    rclpy.init(args=sys.argv)
    node = rclpy.create_node('operator_console')
    camera_topic = node.declare_parameter('camera', '/g1/head_camera/color/image_raw/compressed').value
    competition = node.declare_parameter('competition', False).value
    log_dir = Path(node.declare_parameter('log_dir', '').value or default_log_dir())
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / time.strftime('console_%Y-%m-%d_%H-%M-%S.log')

    state = ConsoleState()
    ros = ConsoleRos(node, state, camera_topic)
    state.log(f'console started, {"COMPETITION" if competition else "practice"} mode; log: {log_path}')

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    app = QApplication(sys.argv)
    window = build_window(state, ros, competition, log_path)
    timer = QTimer()
    timer.timeout.connect(window.refresh)
    timer.start(50)   # 20 Hz
    signal.signal(signal.SIGINT, lambda *_: app.quit())   # Ctrl+C in the terminal closes the window
    window.showMaximized()   # the operator's only window: use the whole screen, whatever its size
    try:
        app.exec_()
    finally:
        window.log_file.close()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
