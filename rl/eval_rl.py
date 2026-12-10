import os
import sys
import csv
import numpy as np
import imageio.v2 as imageio
from stable_baselines3 import SAC

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from rl.fivebar_env import FiveBarReachEnv


def main():
    best_model = os.path.join(PROJECT_ROOT, "results", "rl_task3_best", "best_model.zip")
    final_model = os.path.join(PROJECT_ROOT, "results", "rl_task3_sac_final.zip")
    model_path = best_model if os.path.exists(best_model) else final_model

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No trained model found at {model_path}")

    print(f"Loading trained SAC policy from: {model_path}")
    model = SAC.load(model_path)

    # 1. Quantitative benchmark over 50 random workspace targets
    env = FiveBarReachEnv(randomize_start=True)
    n_episodes = 50
    csv_path = os.path.join(PROJECT_ROOT, "results", "task3_eval_metrics.csv")

    final_errors_mm = []
    settling_times_s = []
    peak_torques = []
    successes = 0

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "target_x_m", "target_z_m",
            "final_error_mm", "settling_time_s", "peak_torque_Nm", "success"
        ])

        for ep in range(n_episodes):
            obs, info = env.reset(seed=1000 + ep)
            target_x, target_z = float(obs[6]), float(obs[7])
            ep_peak_tau = 0.0
            settled_step = None

            for step in range(env.max_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_peak_tau = max(ep_peak_tau, info["peak_torque"])

                if info["is_success"] and settled_step is None:
                    settled_step = step + 1
                elif not info["is_success"]:
                    settled_step = None

                if terminated or truncated:
                    break

            final_err = info["dist_mm"]
            is_succ = bool(info["is_success"])
            settle_t = settled_step * (env.frame_skip * env.model.opt.timestep) if settled_step else np.nan

            final_errors_mm.append(final_err)
            if not np.isnan(settle_t):
                settling_times_s.append(settle_t)
            peak_torques.append(ep_peak_tau)
            successes += int(is_succ)

            writer.writerow([
                ep + 1, f"{target_x:.5f}", f"{target_z:.5f}",
                f"{final_err:.4f}", f"{settle_t:.3f}" if not np.isnan(settle_t) else "N/A",
                f"{ep_peak_tau:.4f}", int(is_succ)
            ])

    print("\n=== Task 3 RL Quantitative Benchmark (50 Random Targets) ===")
    print(f"Success Rate (< 5 mm):  {successes}/{n_episodes} ({100.0 * successes / n_episodes:.1f}%)")
    print(f"Final Error (Mean ± SD): {np.mean(final_errors_mm):.2f} ± {np.std(final_errors_mm):.2f} mm")
    print(f"Final Error (Median):    {np.median(final_errors_mm):.2f} mm (Max: {np.max(final_errors_mm):.2f} mm)")
    if settling_times_s:
        print(f"Mean Settling Time:      {np.mean(settling_times_s):.3f} ± {np.std(settling_times_s):.3f} s")
    print(f"Mean Peak Torque:        {np.mean(peak_torques):.2f} Nm (Limit: 5.00 Nm)")
    print(f"Saved metrics CSV to:    {csv_path}")

    # 2. Record multi-target demonstration GIF (6 sequential waypoints without resetting pose)
    demo_targets = [
        [-0.08, 0.25],
        [0.08, 0.25],
        [0.07, 0.36],
        [-0.07, 0.36],
        [0.00, 0.22],
        [0.00, 0.31],
    ]

    obs, _ = env.reset(seed=7, options={"start_pos": [0.0, 0.31], "target": demo_targets[0]})
    frames = []
    steps_per_target = 90  # 0.9 s per waypoint at 100 Hz control
    render_every = 3       # ~33 fps GIF

    for tgt in demo_targets:
        env.target_pos = np.array(tgt, dtype=np.float64)
        obs = env._get_obs()
        for s in range(steps_per_target):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, _ = env.step(action)
            if s % render_every == 0:
                frames.append(env.render())

    gif_path = os.path.join(PROJECT_ROOT, "results", "task3_rl_reaching.gif")
    imageio.mimsave(gif_path, frames, fps=30, loop=0)
    print(f"Saved multi-target GIF to: {gif_path} ({len(frames)} frames)")
    env.close()


if __name__ == "__main__":
    main()
