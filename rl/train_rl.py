import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from rl.fivebar_env import FiveBarReachEnv


def make_env(seed: int):
    def _init():
        env = FiveBarReachEnv()
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _init


def plot_training_curve(log_dir: str, out_png: str):
    eval_npz = os.path.join(log_dir, "evaluations.npz")
    if not os.path.exists(eval_npz):
        return

    data = np.load(eval_npz)
    timesteps = data["timesteps"]
    results = data["results"]  # shape: (n_evals, n_eval_episodes)

    mean_rew = results.mean(axis=1)
    std_rew = results.std(axis=1)

    plt.figure(figsize=(8, 4.5), dpi=150)
    plt.plot(timesteps, mean_rew, color="#1f77b4", linewidth=2, label="Mean Eval Return")
    plt.fill_between(
        timesteps, mean_rew - std_rew, mean_rew + std_rew, color="#1f77b4", alpha=0.2
    )
    plt.title("Task 3: SAC Training Curve (5-Bar Target Reaching)")
    plt.xlabel("Environment Timesteps")
    plt.ylabel("Episodic Return")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    print(f"Saved training curve to {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Train SAC agent for 5-bar target reaching.")
    parser.add_argument("--timesteps", type=int, default=250_000, help="Total training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto")
    args = parser.parse_args()

    best_dir = os.path.join(PROJECT_ROOT, "results", "rl_task3_best")
    ckpt_dir = os.path.join(PROJECT_ROOT, "results", "rl_task3_checkpoints")
    log_dir = os.path.join(PROJECT_ROOT, "results", "rl_task3_logs")
    final_model_path = os.path.join(PROJECT_ROOT, "results", "rl_task3_sac_final")
    curve_path = os.path.join(PROJECT_ROOT, "results", "task3_training_curve.png")

    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    train_env = DummyVecEnv([make_env(args.seed)])
    eval_env = DummyVecEnv([make_env(args.seed + 100)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_dir,
        log_path=log_dir,
        eval_freq=10_000,
        n_eval_episodes=20,
        deterministic=True,
        render=False,
    )

    ckpt_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=ckpt_dir,
        name_prefix="sac_fivebar",
    )

    policy_kwargs = dict(net_arch=[256, 256])

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        buffer_size=200_000,
        learning_starts=5_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    print("=== Starting Task 3 SAC Training ===")
    print(f"Timesteps: {args.timesteps:,} | Network: [256, 256] MLP | Device: {model.device}\n")

    model.learn(
        total_timesteps=args.timesteps,
        callback=[eval_callback, ckpt_callback],
        progress_bar=True,
    )

    model.save(final_model_path)
    print(f"\nSaved final model to {final_model_path}.zip")
    print(f"Best model checkpoint saved in {best_dir}/best_model.zip")

    plot_training_curve(log_dir, curve_path)

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
