import os
import time
from collections import deque
import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import SAC

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
xml_path = os.path.join(PROJECT_ROOT, "models", "fivebar.xml")
best_model_path = os.path.join(PROJECT_ROOT, "results", "rl_task3_best", "best_model.zip")
final_model_path = os.path.join(PROJECT_ROOT, "results", "rl_task3_sac_final.zip")
model_path = best_model_path if os.path.exists(best_model_path) else final_model_path

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Trained model not found at {model_path}")

print(f"Loading SAC policy: {model_path}", flush=True)
policy = SAC.load(model_path)

model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

q_lb = int(model.joint("joint_left_base").qposadr.item())
q_rb = int(model.joint("joint_right_base").qposadr.item())
v_lb = int(model.joint("joint_left_base").dofadr.item())
v_rb = int(model.joint("joint_right_base").dofadr.item())
act_l = model.actuator("motor_left").id
act_r = model.actuator("motor_right").id
tip_l = model.site("tip_left").id

# Control & circle parameters (100 Hz RL control rate)
frame_skip = 5
dt = model.opt.timestep
ctrl_dt = frame_skip * dt
max_torque = 5.0

xc, zc, radius, period = 0.0, 0.27, 0.05, 5.0
omega = 2.0 * np.pi / period

# Precompute reference circle points for visual overlay
angles = np.linspace(0.0, 2.0 * np.pi, 73)
ref_pts = [np.array([xc + radius * np.cos(a), 0.0, zc + radius * np.sin(a)]) for a in angles]

# Initialize directly from MuJoCo's default resting pose (zero FK/IK used)
mujoco.mj_forward(model, data)

trail = deque(maxlen=150)
trail.append(data.site_xpos[tip_l].copy())


def add_sphere(scene, pos, sphere_radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([sphere_radius, 0.0, 0.0], dtype=np.float64),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).flatten(),
        rgba=np.array(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def add_segment(scene, p1, p2, seg_radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=np.zeros(3),
        pos=np.zeros(3),
        mat=np.eye(3).flatten(),
        rgba=np.array(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, seg_radius, p1, p2)
    scene.ngeom += 1


print("=== Live MuJoCo Viewer: Pure SAC Policy Circular Tracking (No FK/IK) ===", flush=True)
print(f"Center=({xc:.3f}, {zc:.3f}) m | R={radius:.3f} m | T={period:.2f} s | Control={1.0/ctrl_dt:.0f} Hz\n", flush=True)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.0, 0.0, 0.34]
    viewer.cam.distance = 0.90
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = 0.0

    ctrl_step = 0
    while viewer.is_running():
        t = ctrl_step * ctrl_dt
        xd = xc + radius * np.cos(omega * t)
        zd = zc + radius * np.sin(omega * t)

        ee = data.site_xpos[tip_l]
        obs = np.array(
            [
                data.qpos[q_lb],
                data.qpos[q_rb],
                data.qvel[v_lb],
                data.qvel[v_rb],
                ee[0],
                ee[2],
                xd,
                zd,
                xd - ee[0],
                zd - ee[2],
            ],
            dtype=np.float32,
        )

        action, _ = policy.predict(obs, deterministic=True)
        tau = np.clip(action, -1.0, 1.0) * max_torque

        with viewer.lock():
            data.ctrl[act_l] = float(tau[0])
            data.ctrl[act_r] = float(tau[1])
            for _ in range(frame_skip):
                mujoco.mj_step(model, data)

            if ctrl_step % 3 == 0:
                trail.append(data.site_xpos[tip_l].copy())

            viewer.user_scn.ngeom = 0

            # 1. Reference circle (translucent cyan)
            for i in range(len(ref_pts) - 1):
                add_segment(viewer.user_scn, ref_pts[i], ref_pts[i + 1], 0.0015, [0.1, 0.6, 0.95, 0.45])

            # 2. Moving target point on the circle (green sphere)
            add_sphere(viewer.user_scn, [xd, 0.0, zd], 0.006, [0.1, 0.9, 0.25, 0.95])

            # 3. Fading end-effector trajectory tail (bright red)
            pts = list(trail)
            for i in range(len(pts) - 1):
                alpha = (i + 1) / len(pts)
                add_segment(viewer.user_scn, pts[i], pts[i + 1], 0.0025, [0.95, 0.15, 0.15, alpha])

        if ctrl_step % 50 == 0:
            ee_now = data.site_xpos[tip_l]
            err_mm = np.hypot(ee_now[0] - xd, ee_now[2] - zd) * 1e3
            print(
                f"[t={t:5.2f}s | rev={t/period:4.2f}] "
                f"Target=({xd:+.3f}, {zd:.3f}) | EE=({ee_now[0]:+.3f}, {ee_now[2]:.3f}) | "
                f"Err={err_mm:5.2f} mm | Tau=[{tau[0]:+5.2f}, {tau[1]:+5.2f}] Nm",
                flush=True,
            )

        viewer.sync()
        time.sleep(ctrl_dt)
        ctrl_step += 1
