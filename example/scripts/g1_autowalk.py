#!/usr/bin/env python3
"""Autonomous waypoint walking for the Unitree G1 over ROS 2.

The robot's own locomotion controller does the balancing; this script only
streams velocity commands (sport API 7105 on /api/sport/request) and closes the
loop on the robot's odometry (/odommodestate).

Mission syntax (steps separated by ';', distances in metres, angles in degrees,
all relative to the pose the robot had when the step starts, except goto):
    forward D | back D | left D | right D   walk D metres, keeping heading
    turn A                                   turn in place, + = left (CCW)
    goto X Y                                 face (X, Y) and walk there; X, Y in
                                             the frame of the robot's START pose
    wait S                                   stand still for S seconds

Examples:
    # test the logic offline, nothing is sent to the robot
    python3 g1_autowalk.py --sim --mission "forward 1; turn 90; forward 1"
    # on the robot (must already be in walking mode, fsm 500/501/801)
    python3 g1_autowalk.py --mission "forward 1; turn 180; forward 1; turn 180"

Safety:
  * every command carries a 0.5 s duration and is resent at 10 Hz, so if this
    script dies the robot stops on its own within ~0.5 s;
  * Ctrl+C sends a stop command;
  * the script aborts (and stops the robot) if odometry goes stale, the robot
    rejects a command, or a step takes far longer than expected.
  * There is NO obstacle avoidance: clear the path yourself and keep the remote
    in hand.
"""
import argparse
import json
import math
import sys
import time

API_GET_FSM_ID = 7001
API_SET_VELOCITY = 7105
WALK_FSM_IDS = {500, 501, 801}

RATE_HZ = 10.0
CMD_DURATION = 0.5    # s, dead-man: robot stops this long after the last command
ODOM_TIMEOUT = 0.5    # s
POS_TOL = 0.08        # m
YAW_TOL = math.radians(4)
K_POS = 0.8           # 1/s
K_YAW = 1.2           # 1/s
MIN_V = 0.08          # m/s, smaller commands may not make the robot step
MIN_W = 0.15          # rad/s


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v, lim):
    return max(-lim, min(lim, v))


def parse_mission(text):
    nargs = {"forward": 1, "back": 1, "left": 1, "right": 1,
             "turn": 1, "wait": 1, "goto": 2}
    steps = []
    for raw in text.replace("\n", ";").split(";"):
        parts = raw.split()
        if not parts:
            continue
        cmd = parts[0].lower()
        if cmd not in nargs or len(parts) - 1 != nargs[cmd]:
            raise ValueError(f"bad step {raw.strip()!r}; see --help")
        steps.append((cmd, [float(x) for x in parts[1:]]))
    if not steps:
        raise ValueError("empty mission")
    return steps


# --------------------------------------------------------------------------
# Robot back-ends: same interface for the real robot and the offline simulator
# --------------------------------------------------------------------------
class SimRobot:
    """Kinematic stand-in: integrates the commanded velocities."""

    def __init__(self):
        self.x = self.y = self.yaw = 0.0
        self.cmd = (0.0, 0.0, 0.0)
        self.t = time.monotonic()

    def spin(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        vx, vy, wz = self.cmd
        self.x += (vx * math.cos(self.yaw) - vy * math.sin(self.yaw)) * dt
        self.y += (vx * math.sin(self.yaw) + vy * math.cos(self.yaw)) * dt
        self.yaw = wrap(self.yaw + wz * dt)

    def pose(self):
        return self.x, self.y, self.yaw

    def odom_age(self):
        return 0.0

    def send(self, vx, vy, wz, duration=CMD_DURATION):
        self.cmd = (vx, vy, wz)

    def error(self):
        return None

    def check_ready(self):
        print("[sim] skipping fsm check")

    def shutdown(self):
        pass


class RosRobot:
    def __init__(self):
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from unitree_api.msg import Request, Response
        from unitree_go.msg import SportModeState

        self._rclpy, self._Request = rclpy, Request
        rclpy.init()
        self.node = rclpy.create_node("g1_autowalk")
        self._pose = None
        self._odom_t = None
        self._replies = {}
        self._sent = set()
        self._error = None
        self.node.create_subscription(
            SportModeState, "/odommodestate", self._on_odom,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.node.create_subscription(
            Response, "/api/sport/response", self._on_reply, 10)
        self.pub = self.node.create_publisher(Request, "/api/sport/request", 10)

    def _on_odom(self, msg):
        self._pose = (msg.position[0], msg.position[1], msg.imu_state.rpy[2])
        self._odom_t = time.monotonic()

    def _on_reply(self, msg):
        rid = msg.header.identity.id
        if rid in self._sent:
            self._sent.discard(rid)
            self._replies[rid] = msg
            code = msg.header.status.code
            if msg.header.identity.api_id == API_SET_VELOCITY and code != 0:
                self._error = f"robot rejected velocity command (code {code})"

    def spin(self):
        self._rclpy.spin_once(self.node, timeout_sec=0.0)

    def pose(self):
        return self._pose

    def odom_age(self):
        return math.inf if self._odom_t is None else time.monotonic() - self._odom_t

    def error(self):
        return self._error

    def _request(self, api_id, params=None):
        req = self._Request()
        req.header.identity.id = time.monotonic_ns()
        req.header.identity.api_id = api_id
        req.parameter = json.dumps(params) if params is not None else ""
        self._sent.add(req.header.identity.id)
        self.pub.publish(req)
        return req.header.identity.id

    def send(self, vx, vy, wz, duration=CMD_DURATION):
        self._request(API_SET_VELOCITY,
                      {"velocity": [vx, vy, wz], "duration": duration})

    def check_ready(self):
        # wait for odometry
        t0 = time.monotonic()
        while self.odom_age() > ODOM_TIMEOUT:
            self.spin()
            time.sleep(0.02)
            if time.monotonic() - t0 > 5:
                raise RuntimeError("no odometry on /odommodestate "
                                   "(did you source setup.sh?)")
        # ask the robot which locomotion state it is in
        rid = self._request(API_GET_FSM_ID)
        t0 = time.monotonic()
        while rid not in self._replies:
            self.spin()
            time.sleep(0.02)
            if time.monotonic() - t0 > 3:
                raise RuntimeError(
                    "sport service did not answer GetFsmId: the robot's "
                    "locomotion controller is not running. Restart the robot "
                    "and put it in walking mode with the remote.")
        reply = self._replies.pop(rid)
        if reply.header.status.code != 0:
            raise RuntimeError(f"GetFsmId failed, code {reply.header.status.code}")
        fsm = json.loads(reply.data).get("data")
        print(f"robot fsm id: {fsm}")
        if fsm not in WALK_FSM_IDS:
            raise RuntimeError(f"fsm id {fsm} is not a walking state "
                               f"{sorted(WALK_FSM_IDS)}; refusing to walk")

    def shutdown(self):
        self.node.destroy_node()
        self._rclpy.shutdown()


# --------------------------------------------------------------------------
# Mission execution
# --------------------------------------------------------------------------
class Walker:
    def __init__(self, robot, max_vx, max_vy, max_wz, verbose):
        self.robot = robot
        self.max_vx, self.max_vy, self.max_wz = max_vx, max_vy, max_wz
        self.verbose = verbose
        self.origin = None
        self.moved = False  # only send a stop if we ever commanded motion

    def _send(self, vx, vy, wz):
        self.moved = True
        self.robot.send(vx, vy, wz)

    def _tick(self):
        time.sleep(1.0 / RATE_HZ)
        self.robot.spin()
        if self.robot.error():
            raise RuntimeError(self.robot.error())
        if self.robot.odom_age() > ODOM_TIMEOUT:
            raise RuntimeError("odometry stale, stopping")

    def local_pose(self):
        """Pose in the frame of the robot's pose at mission start."""
        x, y, yaw = self.robot.pose()
        x0, y0, yaw0 = self.origin
        dx, dy = x - x0, y - y0
        c, s = math.cos(-yaw0), math.sin(-yaw0)
        return c * dx - s * dy, s * dx + c * dy, wrap(yaw - yaw0)

    def drive_to(self, gx, gy, gyaw, label):
        x, y, yaw = self.local_pose()
        dist0 = math.hypot(gx - x, gy - y)
        dyaw0 = abs(wrap(gyaw - yaw))
        timeout = 10.0 + 3.0 * (dist0 / self.max_vx + dyaw0 / self.max_wz)
        t0 = time.monotonic()
        while True:
            x, y, yaw = self.local_pose()
            ex_w, ey_w = gx - x, gy - y
            eyaw = wrap(gyaw - yaw)
            dist = math.hypot(ex_w, ey_w)
            if dist < POS_TOL and abs(eyaw) < YAW_TOL:
                return
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f"{label}: timed out after {timeout:.0f} s "
                                   f"(remaining {dist:.2f} m, "
                                   f"{math.degrees(eyaw):.0f} deg)")
            # position error in the robot's body frame
            c, s = math.cos(-yaw), math.sin(-yaw)
            ex, ey = c * ex_w - s * ey_w, s * ex_w + c * ey_w
            vx, vy = K_POS * ex, K_POS * ey
            if dist >= POS_TOL:
                v = math.hypot(vx, vy)
                if v < MIN_V:
                    vx, vy = vx * MIN_V / v, vy * MIN_V / v
            else:
                vx = vy = 0.0
            # walking sideways while badly misaligned is slow; turn first
            if abs(eyaw) > math.radians(30):
                vx *= 0.3
                vy *= 0.3
            wz = K_YAW * eyaw
            if abs(eyaw) >= YAW_TOL and abs(wz) < MIN_W:
                wz = math.copysign(MIN_W, wz)
            elif abs(eyaw) < YAW_TOL:
                wz = 0.0
            vx = clamp(vx, self.max_vx)
            vy = clamp(vy, self.max_vy)
            wz = clamp(wz, self.max_wz)
            self._send(vx, vy, wz)
            if self.verbose:
                print(f"  pose ({x:+.2f}, {y:+.2f}, {math.degrees(yaw):+5.0f}°) "
                      f"cmd vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f}")
            self._tick()

    def run(self, steps):
        self.origin = self.robot.pose()
        for i, (cmd, args) in enumerate(steps, 1):
            label = f"step {i}/{len(steps)}: {cmd} {' '.join(f'{a:g}' for a in args)}"
            print(label)
            x, y, yaw = self.local_pose()
            if cmd == "wait":
                t_end = time.monotonic() + args[0]
                while time.monotonic() < t_end:
                    self._send(0.0, 0.0, 0.0)
                    self._tick()
                continue
            if cmd == "turn":
                self.drive_to(x, y, wrap(yaw + math.radians(args[0])), label)
                continue
            if cmd == "goto":
                gx, gy = args
                if math.hypot(gx - x, gy - y) < POS_TOL:
                    continue
                bearing = math.atan2(gy - y, gx - x)
                self.drive_to(x, y, bearing, label + " (turning)")
                self.drive_to(gx, gy, bearing, label)
                continue
            # straight moves in the robot's current heading
            d = args[0]
            fwd, side = {"forward": (d, 0), "back": (-d, 0),
                         "left": (0, d), "right": (0, -d)}[cmd]
            gx = x + fwd * math.cos(yaw) - side * math.sin(yaw)
            gy = y + fwd * math.sin(yaw) + side * math.cos(yaw)
            self.drive_to(gx, gy, yaw, label)
        x, y, yaw = self.local_pose()
        print(f"mission done; final pose relative to start: "
              f"x={x:+.2f} m y={y:+.2f} m yaw={math.degrees(yaw):+.0f}°")

    def stop(self):
        if not self.moved:
            return
        for _ in range(3):
            self.robot.send(0.0, 0.0, 0.0, duration=1.0)
            self.robot.spin()
            time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mission", required=True, help="steps, e.g. \"forward 1; turn 90\"")
    ap.add_argument("--sim", action="store_true",
                    help="offline kinematic simulation, sends nothing to the robot")
    ap.add_argument("--max-vx", type=float, default=0.3, help="m/s (default 0.3)")
    ap.add_argument("--max-vy", type=float, default=0.2, help="m/s (default 0.2)")
    ap.add_argument("--max-wz", type=float, default=0.5, help="rad/s (default 0.5)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every command")
    args = ap.parse_args()

    for name, val, hard in (("max-vx", args.max_vx, 0.8),
                            ("max-vy", args.max_vy, 0.4),
                            ("max-wz", args.max_wz, 1.0)):
        if not 0 < val <= hard:
            ap.error(f"--{name} must be in (0, {hard}]")

    steps = parse_mission(args.mission)
    robot = SimRobot() if args.sim else RosRobot()
    walker = Walker(robot, args.max_vx, args.max_vy, args.max_wz, args.verbose)
    code = 0
    try:
        robot.check_ready()
        walker.run(steps)
    except KeyboardInterrupt:
        print("\ninterrupted")
        code = 130
    except RuntimeError as e:
        print(f"ABORT: {e}", file=sys.stderr)
        code = 1
    finally:
        walker.stop()
        robot.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
