"""Drive Doggo with the keyboard over the training-style terrain course in MuJoCo.

    python play.py                  # interactive window
    python play.py --tile stairs_up # start on a tile
    python play.py --shot out.png --tile railway --seconds 6   # offscreen render

Doggo starts lying down. T stands it up / lies it down; any move key while lying makes it stand
up first and then go. It only lies down where the ground under it is fairly flat.

Keys (hold to move, release to stand):
    T             stand up / lie down
    W / Up        forward           S / Down     backward
    A / Left      turn left         D / Right    turn right
    Q / E         strafe left / right
    Shift         faster            Space        stop and stand
    Z / X         body lower / higher (0.25-0.44 m, height-command policies only)
    1-9           jump to a terrain tile (see the HUD list)       Tab   next tile
    R             reset at the current tile start
    C             camera: chase / orbit / top-down      mouse drag + scroll: orbit and zoom the camera
    V             show the height-scan rays the policy sees       H   hide / show the help text
    P             pause           F  save a screenshot            Esc  quit
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np

import build_scene
import terrain
from sim import DEFAULT_POLICY, H_MIN, H_NOMINAL, DoggoSim

HERE = Path(__file__).resolve().parent
WALK, FAST = 0.8, 1.2          # forward m/s (0.8 is what the README evaluates; the policy was trained to 1.5)
BACK, STRAFE, TURN, TURN_FAST = 0.5, 0.5, 1.0, 1.4
ACCEL, TURN_ACCEL = 2.5, 6.0  # how fast the command ramps (m/s^2, rad/s^2), so keys do not jerk the robot
HEIGHT_RATE = 0.12            # m/s the body-height command moves while Z / X is held
HEADING_GAIN = 0.5            # training's heading-command stiffness


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def approach(value, target, rate, dt):
    return target if abs(target - value) <= rate * dt else value + math.copysign(rate * dt, target - value)


class Teleop:
    """Turns held keys into a velocity command like the one the policy was trained on."""

    def __init__(self):
        self.cmd = np.zeros(3)
        self.heading = 0.0

    def reset(self, yaw):
        self.cmd[:] = 0
        self.heading = yaw

    def update(self, keys, yaw, dt):
        """keys: dict name -> bool. Returns (command, stand)."""
        fwd = float(keys["fwd"]) - float(keys["back"])
        side = float(keys["left"]) - float(keys["right"])  # strafe, +y is the robot's left
        turn = float(keys["turn_l"]) - float(keys["turn_r"])
        fast = keys["fast"]
        moving = fwd or side or turn
        if not moving or keys["stop"]:
            self.cmd[:] = 0
            self.heading = yaw
            return self.cmd.copy(), True
        vx = (FAST if fast else WALK) * fwd if fwd > 0 else BACK * fwd
        vy = STRAFE * side
        if turn:
            wz = (TURN_FAST if fast else TURN) * turn
            self.heading = yaw
        else:
            # hold the heading while walking (the policy was trained with heading commands)
            wz = float(np.clip(HEADING_GAIN * wrap(self.heading - yaw), -TURN, TURN))
        self.cmd[0] = approach(self.cmd[0], vx, ACCEL, dt)
        self.cmd[1] = approach(self.cmd[1], vy, ACCEL, dt)
        self.cmd[2] = approach(self.cmd[2], wz, TURN_ACCEL, dt)
        return self.cmd.copy(), False


class Camera:
    MODES = ("chase", "orbit", "top")

    def __init__(self):
        self.mode = 0
        self.azimuth, self.lookat = None, None
        self.offset_az, self.offset_el, self.distance = 0.0, 0.0, 2.6

    def cycle(self):
        self.mode = (self.mode + 1) % len(self.MODES)

    def apply(self, cam, sim, dt):
        pos = sim.data.xpos[sim.body].copy()
        pos[2] -= 0.12
        self.lookat = pos if self.lookat is None else self.lookat + (pos - self.lookat) * min(1.0, 8.0 * dt)
        yaw_deg = math.degrees(sim.yaw())
        mode = self.MODES[self.mode]
        target_az = {"chase": yaw_deg - 28.0, "orbit": 128.0, "top": 90.0}[mode] + self.offset_az
        if self.azimuth is None:
            self.azimuth = target_az
        # follow the robot's heading smoothly (shortest way round)
        self.azimuth += ((target_az - self.azimuth + 180) % 360 - 180) * min(1.0, 2.5 * dt)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.lookat
        cam.distance = self.distance * (2.6 if mode == "top" else 1.0)
        cam.azimuth = self.azimuth
        cam.elevation = {"chase": -17.0, "orbit": -20.0, "top": -80.0}[mode] + self.offset_el


def tile_at(x, y, tiles):
    for (name, xy, _), (r, c) in zip(tiles, [(r, c) for r in range(3) for c in range(3)]):
        ox, oy = terrain.tile_origin(r, c)
        if ox <= x <= ox + terrain.TILE and oy <= y <= oy + terrain.TILE:
            return name
    return "open ground"


def hud_text(sim, tiles, teleop_cmd, paused, camera, show_help):
    lin, ang = sim.body_velocity()
    pos = sim.data.xpos[sim.body]
    top = (f"terrain: {tile_at(pos[0], pos[1], tiles)}\n"
           f"mode: {'PAUSED' if paused else sim.status()}   camera: {camera.MODES[camera.mode]}\n"
           f"command  vx {teleop_cmd[0]:+.2f}  vy {teleop_cmd[1]:+.2f}  wz {teleop_cmd[2]:+.2f}\n"
           f"measured vx {lin[0]:+.2f}  vy {lin[1]:+.2f}  wz {ang[2]:+.2f}\n"
           f"body height {sim.body_height():.2f} m" + (f" (cmd {sim.height_cmd:.2f})" if sim.has_height else "") + f"   tilt {math.degrees(math.acos(max(-1, min(1, sim.upright())))):.0f} deg")
    if sim.fallen():
        top += "\n\nFALLEN - press R to reset"
    left = ("T stand up / lie down   W/S forward back   A/D turn   Q/E strafe\nShift fast   Space stop   Z/X body lower-higher   release = stand\n"
            "R reset   Tab next tile   C camera   V scan   P pause   F shot   H hide help\n"
            + "  ".join(f"{i + 1}:{t[0]}" for i, t in enumerate(tiles))) if show_help else ""
    return top, left


def add_scan_markers(scn, sim):
    """Little dots where the policy's height-scan rays land (colour = height value)."""
    d = sim.data
    pos = d.xpos[sim.body]
    yaw = sim.yaw()
    c, s = math.cos(yaw), math.sin(yaw)
    scan = sim.last_scan
    for (gx, gy), v in zip(sim.grid, scan):
        if scn.ngeom >= scn.maxgeom - 1:
            break
        x = pos[0] + gx * c - gy * s
        y = pos[1] + gx * s + gy * c
        z = pos[2] - v - 0.5
        g = scn.geoms[scn.ngeom]
        t = float(np.clip((v + 0.5) / 1.0, 0, 1))
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.014, 0, 0]), np.array([x, y, z + 0.01]),
                            np.eye(3).ravel(), np.array([1.0 - t, 0.35 + 0.4 * t, t, 0.9], dtype=np.float32))
        scn.ngeom += 1


def make_sim(args):
    path, tiles = build_scene.build(friction=args.friction, difficulty=args.difficulty, seed=args.seed)
    sim = DoggoSim(path, policy=args.policy, delay=args.delay, noise=args.noise, start=args.start)
    sim.last_scan = np.zeros(187)
    scan_fn = sim.height_scan

    def cached_scan():  # remember it for the V overlay without ray-casting twice
        sim.last_scan = scan_fn()
        return sim.last_scan

    sim.height_scan = cached_scan
    return sim, tiles


def start_tile(sim, tiles, index):
    name, xy, yaw = tiles[index]
    sim.reset(xy, yaw)
    return name


def run_offscreen(args, sim, tiles, index):
    """Headless: optionally walk forward, then save a PNG (and/or a video)."""
    import imageio.v2 as imageio

    start_tile(sim, tiles, index)
    camera, mjcam = Camera(), mujoco.MjvCamera()
    camera.distance = args.distance
    renderer = mujoco.Renderer(sim.model, height=args.height, width=args.width)
    opt = mujoco.MjvOption()
    writer = imageio.get_writer(str(args.video), fps=30, macro_block_size=1) if args.video else None
    dt, frames = 0.02, 0
    n = int(args.seconds / dt)
    for i in range(n):
        sim.step((args.speed, 0, 0) if args.speed > 0 and i > 50 else (0, 0, 0), stand=not (args.speed > 0 and i > 50))
        camera.apply(mjcam, sim, dt)
        if args.overview:
            w_, h_ = terrain.course_extent()
            mjcam.lookat[:] = (w_ / 2, h_ / 2, 0.0)
            mjcam.distance, mjcam.azimuth, mjcam.elevation = 52.0, 90.0, -58.0
        if writer and i % 5 == 0 or i == n - 1:
            renderer.update_scene(sim.data, camera=mjcam, scene_option=opt)
            if args.scan:
                add_scan_markers(renderer.scene, sim)
            img = renderer.render()
            if writer and i % 5 == 0:
                writer.append_data(img)
    if args.shot:
        imageio.imwrite(str(args.shot), img)
        print("saved", args.shot)
    if writer:
        writer.close()
        print("saved", args.video)


def run_interactive(args, sim, tiles, index):
    import glfw

    if not glfw.init():
        raise SystemExit("could not initialise GLFW")
    glfw.window_hint(glfw.SAMPLES, 4)
    window = glfw.create_window(args.width, args.height, "Doggo - terrain course", None, None)
    if not window:
        raise SystemExit("could not open a window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)

    model, data = sim.model, sim.data
    scn = mujoco.MjvScene(model, maxgeom=4000)
    ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    opt, mjcam = mujoco.MjvOption(), mujoco.MjvCamera()
    cam = Camera()
    cam.distance = args.distance
    teleop = Teleop()
    state = dict(paused=False, show_help=True, show_scan=args.scan, tile=index, shot=False, orbit=None)

    def reset():
        start_tile(sim, tiles, state["tile"])
        state["sim_t"] = 0.0
        teleop.reset(0.0)
        cam.lookat = cam.azimuth = None

    def on_key(win, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_T:
            sim.toggle_posture()
        elif key == glfw.KEY_R:
            reset()
        elif key == glfw.KEY_TAB:
            state["tile"] = (state["tile"] + 1) % len(tiles)
            reset()
        elif glfw.KEY_1 <= key <= glfw.KEY_9:
            state["tile"] = key - glfw.KEY_1
            reset()
        elif key == glfw.KEY_C:
            cam.cycle()
        elif key == glfw.KEY_V:
            state["show_scan"] = not state["show_scan"]
        elif key == glfw.KEY_H:
            state["show_help"] = not state["show_help"]
        elif key == glfw.KEY_P:
            state["paused"] = not state["paused"]
        elif key == glfw.KEY_F:
            state["shot"] = True

    def on_mouse(win, x, y):
        if state["orbit"] is not None:
            px, py = state["orbit"]
            cam.offset_az -= (x - px) * 0.3
            cam.offset_el = float(np.clip(cam.offset_el - (y - py) * 0.3, -50, 40))
            state["orbit"] = (x, y)

    def on_button(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            state["orbit"] = glfw.get_cursor_pos(win) if action == glfw.PRESS else None

    def on_scroll(win, dx, dy):
        cam.distance = float(np.clip(cam.distance * (0.9 ** dy), 0.8, 12.0))

    glfw.set_key_callback(window, on_key)
    glfw.set_cursor_pos_callback(window, on_mouse)
    glfw.set_mouse_button_callback(window, on_button)
    glfw.set_scroll_callback(window, on_scroll)

    def held(*codes):
        return any(glfw.get_key(window, k) == glfw.PRESS for k in codes)

    reset()
    dt = 0.02
    last, acc = time.monotonic(), 0.0
    command, stand = np.zeros(3), True
    while not glfw.window_should_close(window):
        glfw.poll_events()
        now = time.monotonic()
        acc += min(now - last, 0.1)
        last = now
        keys = dict(
            fwd=held(glfw.KEY_W, glfw.KEY_UP), back=held(glfw.KEY_S, glfw.KEY_DOWN),
            turn_l=held(glfw.KEY_A, glfw.KEY_LEFT), turn_r=held(glfw.KEY_D, glfw.KEY_RIGHT),
            left=held(glfw.KEY_Q), right=held(glfw.KEY_E),
            fast=held(glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT), stop=held(glfw.KEY_SPACE))
        lower, raise_ = held(glfw.KEY_Z, glfw.KEY_PAGE_DOWN), held(glfw.KEY_X, glfw.KEY_PAGE_UP)
        if not state["paused"]:
            steps = 0
            while acc >= dt and steps < 3:
                command, stand = teleop.update(keys, sim.yaw(), dt)
                if sim.has_height:
                    sim.height_cmd = float(np.clip(sim.height_cmd + HEIGHT_RATE * dt * (raise_ - lower), H_MIN, H_NOMINAL))
                if state["sim_t"] < args.controller_delay:
                    sim.step_motors_off()  # Doggo's controller not started yet
                else:
                    sim.step(command, stand=stand)
                state["sim_t"] += dt
                acc -= dt
                steps += 1
            acc = min(acc, dt)
        else:
            acc = 0.0

        with np.errstate(all="ignore"):
            cam.apply(mjcam, sim, 1 / 60)
        w, h = glfw.get_framebuffer_size(window)
        viewport = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjv_updateScene(model, data, opt, None, mjcam, mujoco.mjtCatBit.mjCAT_ALL, scn)
        if state["show_scan"]:
            add_scan_markers(scn, sim)
        mujoco.mjr_render(viewport, scn, ctx)
        top, left = hud_text(sim, tiles, command, state["paused"], cam, state["show_help"])
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, viewport, top, "", ctx)
        if left:
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, viewport, left, "", ctx)
        if state["shot"]:
            state["shot"] = False
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(rgb, None, viewport, ctx)
            import imageio.v2 as imageio
            out = HERE / f"screenshot_{int(time.time())}.png"
            imageio.imwrite(str(out), np.flipud(rgb))
            print("saved", out)
        glfw.swap_buffers(window)
    glfw.terminate()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tile", default="flat", help="start tile: " + ", ".join(t for row in terrain.LAYOUT for t in row))
    p.add_argument("--difficulty", type=float, default=1.0, help="0..1; 1.0 = the hardest training row")
    p.add_argument("--friction", type=float, default=0.65)
    p.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="rsl-rl checkpoint (.pt); 235- or 236-input")
    p.add_argument("--delay", type=int, default=2, help="motor command delay in 2 ms physics steps (0-4)")
    p.add_argument("--seed", type=int, default=0, help="terrain randomness")
    p.add_argument("--start", choices=("lying", "standing"), default="lying", help="start lying down (stands up when asked) or standing")
    p.add_argument("--controller-delay", type=float, default=0.0, help="seconds with Doggo's controller off (motors limp) "
                   "before it starts, like a shared scene where its controller is started later")
    p.add_argument("--noise", type=float, default=1.0, help="sensor noise as in training (1); 0 = none (it may then stay planted when told to walk)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--distance", type=float, default=2.6, help="camera distance")
    p.add_argument("--overview", action="store_true", help="offscreen: bird's-eye view of the whole course")
    p.add_argument("--scan", action="store_true", help="draw the height-scan rays")
    p.add_argument("--shot", type=Path, help="offscreen: save a PNG instead of opening a window")
    p.add_argument("--video", type=Path, help="offscreen: save an MP4")
    p.add_argument("--seconds", type=float, default=6.0, help="offscreen: how long to run")
    p.add_argument("--speed", type=float, default=0.0, help="offscreen: forward command (0 = stand)")
    args = p.parse_args()

    sim, tiles = make_sim(args)
    names = [t[0] for t in tiles]
    if args.tile not in names:
        p.error(f"unknown tile {args.tile!r}; choose from {names}")
    index = names.index(args.tile)
    if args.shot or args.video:
        run_offscreen(args, sim, tiles, index)
    else:
        run_interactive(args, sim, tiles, index)


if __name__ == "__main__":
    main()
