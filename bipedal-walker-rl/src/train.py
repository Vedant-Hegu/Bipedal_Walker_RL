"""
Phase 1: initial PPO training on BipedalWalker-v3.

Trains a PPO agent from scratch, saving a checkpoint every CHECKPOINT_FREQ
steps (used later to build a training-progress montage) and separately
tracking the single best-performing checkpoint via EvalCallback.

Usage:
    python src/train.py
"""
import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy

LOG_DIR = "logs"
BEST_MODEL_DIR = "models/best_model_phase1"
CHECKPOINT_DIR = "models/checkpoints_phase1"
CHECKPOINT_FREQ = 50_000
TOTAL_TIMESTEPS = 1_000_000
N_ENVS = 4


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(BEST_MODEL_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = make_vec_env("BipedalWalker-v3", n_envs=N_ENVS, monitor_dir=LOG_DIR)
    eval_env = make_vec_env("BipedalWalker-v3", n_envs=1)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(CHECKPOINT_FREQ // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ckpt",
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=BEST_MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=10_000,
        n_eval_episodes=5,
        deterministic=True,
    )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log=LOG_DIR,
        ent_coef=0.01,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
        callback=[checkpoint_callback, eval_callback],
    )

    final_path = f"{CHECKPOINT_DIR}/ckpt_final"
    model.save(final_path)
    print(f"Training done. Final model saved to {final_path}.zip")
    print(f"Best model (by eval score during training) saved to {BEST_MODEL_DIR}/best_model.zip")

    plain_eval_env = gym.make("BipedalWalker-v3")
    mean_reward, std_reward = evaluate_policy(model, plain_eval_env, n_eval_episodes=10)
    plain_eval_env.close()
    print(f"Final model TRUE score: {mean_reward:.1f} +/- {std_reward:.1f}")


if __name__ == "__main__":
    main()
