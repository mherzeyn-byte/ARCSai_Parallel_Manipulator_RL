import os
import sys
from collections import deque
import numpy as np
import mujoco
import imageio.v2 as imageio

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kinematics.fk import FK, IK

os.makedirs("results", exist_ok=True)

model = mujoco.MjModel.from_xml_path("models/fivebar.xml")
data = mujoco.MjData(model)

q_lb = int(model.joint("joint_left_base").qposadr.item())
q_le = int(model.joint("joint_left_elbow").qposadr.item())
q_rb = int(model.joint("joint_right_base").qposadr.item())
q_re = int(model.joint("joint_right_elbow").qposadr.item())
v_lb = int(model.joint("joint_left_base").dofadr.item())
v_rb = int(model.joint("joint_right_base").dofadr.item())
act_l = model.actuator("motor_left").id
act_r = model.actuator("motor_right").id
tip_l = model.site("tip_left").id

def add_segment(scene, p1, p2, radius, rgba):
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
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, p1, p2)
    scene.ngeom += 1

# Circle and simulation settings
xc, zc, radius, period = 0.0, 0.27, 0.055, 4.0
omega = 2.0 * np.pi / period
dt = model.opt.timestep
fps = 30
render_every = int(round(1.0 / (fps * dt)))
total_steps = int(round(1.5 * period / dt))  # 1.5 loops so the trail builds cleanly

# Precompute reference circle points for static overlay
angles = np.linspace(0.0, 2.0 * np.pi, 73)
ref_pts = [np.array([xc + radius * np.cos(a), 0.0, zc + radius * np.sin(a)]) for a in angles]

# Initialize robot at t=0 on the circle
q0 = IK(xc + radius, zc)
_, q0_pass = FK(q0, return_passive=True)
data.qpos[q_lb], data.qpos[q_le] = q0[0], q0_pass[0]
data.qpos[q_rb], data.qpos[q_re] = q0[1], q0_pass[1]
mujoco.mj_forward(model, data)

# Offscreen renderer & front-facing X-Z camera
renderer = mujoco.Renderer(model, height=480, width=640)
cam = mujoco.MjvCamera()
cam.lookat[:] = [0.0, 0.0, 0.34]
cam.distance = 0.90
cam.azimuth = 90.0   # Camera on -Y side looking straight at the X-Z plane
cam.elevation = 0.0

kp, kd, ki = 65.0, 3.0, 40.0
integral = np.zeros(2)
q_des_prev = q0.copy()

trail = deque(maxlen=90)  # Stores ~3 seconds of trajectory tail at 30 fps
frames = []

for step in range(total_steps):
    t = step * dt
    xd = xc + radius * np.cos(omega * t)
    zd = zc + radius * np.sin(omega * t)

    q_des = IK(xd, zd)
    qd_des = (q_des - q_des_prev) / dt if step > 0 else np.zeros(2)
    q_des_prev = q_des.copy()

    q_cur = np.array([data.qpos[q_lb], data.qpos[q_rb]])
    v_cur = np.array([data.qvel[v_lb], data.qvel[v_rb]])

    err = q_des - q_cur
    integral = np.clip(integral + err * dt, -0.15, 0.15)
    tau = np.clip(kp * err + kd * (qd_des - v_cur) + ki * integral, -5.0, 5.0)

    data.ctrl[act_l], data.ctrl[act_r] = tau[0], tau[1]
    mujoco.mj_step(model, data)

    if step % render_every == 0:
        trail.append(data.site_xpos[tip_l].copy())

        renderer.update_scene(data, camera=cam)

        # 1. Draw target reference circle (translucent cyan)
        for i in range(len(ref_pts) - 1):
            add_segment(renderer.scene, ref_pts[i], ref_pts[i + 1], 0.0018, [0.1, 0.6, 0.95, 0.45])

        # 2. Draw fading end-effector trajectory tail (bright red)
        pts = list(trail)
        for i in range(len(pts) - 1):
            alpha = (i + 1) / len(pts)
            add_segment(renderer.scene, pts[i], pts[i + 1], 0.0028, [0.95, 0.15, 0.15, alpha])

        frames.append(renderer.render())

renderer.close()

out_path = "results/task2_ik_circle.gif"
imageio.mimsave(out_path, frames, fps=fps, loop=0)
print(f"Saved {len(frames)} frames to {out_path}")
