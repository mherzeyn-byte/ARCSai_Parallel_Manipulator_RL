import os
import sys
import csv
import time
from collections import deque
import numpy as np
import mujoco
import mujoco.viewer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kinematics.fk import FK, IK

os.makedirs("results", exist_ok=True)
LOG_CSV_PATH = "results/task2_live_log.csv"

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

# Circle & controller parameters
xc, zc, radius, period = 0.0, 0.27, 0.05, 5.0
omega = 2.0 * np.pi / period
dt = model.opt.timestep
kp, kd, ki = 65.0, 3.0, 40.0

# Precompute reference circle waypoints for visual overlay
angles = np.linspace(0.0, 2.0 * np.pi, 73)
ref_pts = [np.array([xc + radius * np.cos(a), 0.0, zc + radius * np.sin(a)]) for a in angles]

# Place robot on the t=0 starting point of the circle
q0 = IK(xc + radius, zc)
_, q0_pass = FK(q0, return_passive=True)
data.qpos[q_lb], data.qpos[q_le] = q0[0], q0_pass[0]
data.qpos[q_rb], data.qpos[q_re] = q0[1], q0_pass[1]
mujoco.mj_forward(model, data)

integral = np.zeros(2)
q_des_prev = q0.copy()

trail = deque(maxlen=150)  # ~5 seconds of trail when sampled every 16 steps
trail.append(data.site_xpos[tip_l].copy())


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


print("=== Five-Bar Circular Trajectory Tracking ===", flush=True)
print(f"Center=({xc:.3f}, {zc:.3f}) m | R={radius:.3f} m | T={period:.2f} s | dt={dt:.4f} s", flush=True)
print(f"PID Gains: Kp={kp}, Kd={kd}, Ki={ki} | Logging telemetry to {LOG_CSV_PATH}\n", flush=True)

sq_err_sum = 0.0
max_err_mm = 0.0
peak_tau = np.zeros(2)
step = 0

csv_file = open(LOG_CSV_PATH, mode="w", newline="")
writer = csv.writer(csv_file)
writer.writerow([
    "time_s", "xd_m", "zd_m", "x_ee_m", "z_ee_m", "err_mm",
    "qL_des_rad", "qR_des_rad", "qL_rad", "qR_rad", "tauL_Nm", "tauR_Nm"
])

try:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.34]
        viewer.cam.distance = 0.90
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = 0.0

        while viewer.is_running():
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

            with viewer.lock():
                data.ctrl[act_l], data.ctrl[act_r] = tau[0], tau[1]
                mujoco.mj_step(model, data)

                if step % 16 == 0:
                    trail.append(data.site_xpos[tip_l].copy())

                viewer.user_scn.ngeom = 0
                for i in range(len(ref_pts) - 1):
                    add_segment(viewer.user_scn, ref_pts[i], ref_pts[i + 1], 0.0015, [0.1, 0.6, 0.95, 0.45])

                pts = list(trail)
                for i in range(len(pts) - 1):
                    alpha = (i + 1) / len(pts)
                    add_segment(viewer.user_scn, pts[i], pts[i + 1], 0.0025, [0.95, 0.15, 0.15, alpha])

            ee = data.site_xpos[tip_l]
            err_mm = float(np.hypot(ee[0] - xd, ee[2] - zd) * 1e3)
            sq_err_sum += err_mm ** 2
            max_err_mm = max(max_err_mm, err_mm)
            peak_tau = np.maximum(peak_tau, np.abs(tau))

            # Log to CSV at 50 Hz (every 10 physics steps)
            if step % 10 == 0:
                writer.writerow([
                    f"{t:.4f}", f"{xd:.6f}", f"{zd:.6f}",
                    f"{ee[0]:.6f}", f"{ee[2]:.6f}", f"{err_mm:.4f}",
                    f"{q_des[0]:.6f}", f"{q_des[1]:.6f}",
                    f"{q_cur[0]:.6f}", f"{q_cur[1]:.6f}",
                    f"{tau[0]:.4f}", f"{tau[1]:.4f}"
                ])

            # Print console log every 0.5 s (250 steps)
            if step % 250 == 0:
                print(
                    f"[t={t:5.2f}s | rev={t/period:4.2f}] "
                    f"Target=({xd:+.3f}, {zd:.3f}) | EE=({ee[0]:+.3f}, {ee[2]:.3f}) | "
                    f"Err={err_mm:5.2f} mm | Tau=[{tau[0]:+5.2f}, {tau[1]:+5.2f}] Nm",
                    flush=True
                )

            viewer.sync()
            time.sleep(dt)
            step += 1

except KeyboardInterrupt:
    print("\nStopped by user.", flush=True)
finally:
    csv_file.close()
    if step > 0:
        rmse_mm = np.sqrt(sq_err_sum / step)
        print("\n=== Run Summary ===", flush=True)
        print(f"Duration: {step * dt:.2f} s ({step} steps, {step * dt / period:.2f} revolutions)", flush=True)
        print(f"Tracking RMSE: {rmse_mm:.3f} mm | Max Error: {max_err_mm:.3f} mm", flush=True)
        print(f"Peak Torques: Left={peak_tau[0]:.2f} Nm, Right={peak_tau[1]:.2f} Nm (limit: 5.00 Nm)", flush=True)
        print(f"Saved detailed telemetry to: {LOG_CSV_PATH}", flush=True)