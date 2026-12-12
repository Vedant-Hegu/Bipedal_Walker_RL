"""
Phase 2/3: self-improving training loop.

Continues training an existing model, round after round, always resuming
from the previous round's result (never restarting from scratch). Each
round's TRUE score is measured on the plain, unshaped environment for a
fair comparison. Stops early if a strong, consistent target is reached
after a minimum number of rounds.

This is the core "the more it trains, the better it gets" loop: pass it a
starting model and a reward wrapper, and it keeps improving on its own.

Usage:
    python src/continue_training.py --starting-model models/best_model_phase1/best_model.zip --wrapper posture
    python src/continue_training.py --starting-model models/round3_final.zip --wrapper strict
"""
import argparse
import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy

from reward_wrappers import SpeedBonusWrapper, PostureBonusWrapper, StrictWalkingWrapperV2

WRAPPERS = {
    "speed": SpeedBonusWrapper,
    "posture": PostureBonusWrapper,
    "strict": StrictWalkingWrapperV2,
}


def run_self_improving_loop(
    starting_model_path: str,
    wrapper_name: str,
    output_dir: str = "models/self_improving",
    timesteps_per_round: int = 200_000,
    max_rounds: int = 10,
    min_rounds: int = 1,
    target_mean_reward: float = 280.0,
    target_max_std: float = 25.0,
    n_envs: int = 4,
):
    os.makedirs(output_dir, exist_ok=True)
    wrapper_cls = WRAPPERS[wrapper_name]

    current_model_path = starting_model_path
    round_results = []

    for round_num in range(1, max_rounds + 1):
        print(f"\n{'=' * 60}\nROUND {round_num} - continuing from: {current_model_path}\n{'=' * 60}")

        round_log_dir = f"{output_dir}/logs_round{round_num}"
        round_best_dir = f"{output_dir}/best_round{round_num}"
        os.makedirs(round_log_dir, exist_ok=True)
        os.makedirs(round_best_dir, exist_ok=True)

        train_env = make_vec_env(
            "BipedalWalker-v3", n_envs=n_envs, monitor_dir=round_log_dir, wrapper_class=wrapper_cls
        )
        eval_env_shaped = make_vec_env("BipedalWalker-v3", n_envs=1, wrapper_class=wrapper_cls)

        eval_callback = EvalCallback(
            eval_env_shaped,
            best_model_save_path=round_best_dir,
            log_path=round_log_dir,
            eval_freq=10_000,
            n_eval_episodes=5,
            deterministic=True,
        )

        round_model = PPO.load(current_model_path, env=train_env)
        round_model.learn(
            total_timesteps=timesteps_per_round,
            progress_bar=True,
            callback=eval_callback,
            reset_num_timesteps=False,
        )

        round_model_path = f"{output_dir}/round{round_num}_final.zip"
        round_model.save(round_model_path)

        # Always evaluate on the PLAIN environment - the true, unshaped score -
        # so rounds are comparable regardless of which reward wrapper was used.
        plain_eval_env = gym.make("BipedalWalker-v3")
        mean_reward, std_reward = evaluate_policy(round_model, plain_eval_env, n_eval_episodes=10)
        plain_eval_env.close()

        print(f"Round {round_num} TRUE score: {mean_reward:.1f} +/- {std_reward:.1f}")
        round_results.append((round_num, mean_reward, std_reward, round_model_path))
        current_model_path = round_model_path

        if round_num >= min_rounds and mean_reward >= target_mean_reward and std_reward <= target_max_std:
            print(f"Target reached (>= {target_mean_reward}, std <= {target_max_std}). Stopping.")
            break

    print("\n\n===== SUMMARY =====")
    for r in round_results:
        print(f"Round {r[0]}: {r[1]:.1f} +/- {r[2]:.1f}  ->  {r[3]}")

    best_round = max(round_results, key=lambda r: r[1])
    print(f"\nBest round: {best_round[0]} with {best_round[1]:.1f} +/- {best_round[2]:.1f}")
    print(f"Best model: {best_round[3]}")
    return round_results, best_round[3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continue training a BipedalWalker model, round after round.")
    parser.add_argument("--starting-model", required=True, help="Path to the .zip model to continue from")
    parser.add_argument("--wrapper", choices=list(WRAPPERS.keys()), default="posture",
                         help="Which reward-shaping wrapper to train with")
    parser.add_argument("--timesteps-per-round", type=int, default=200_000)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--min-rounds", type=int, default=1)
    parser.add_argument("--target-mean-reward", type=float, default=280.0)
    parser.add_argument("--target-max-std", type=float, default=25.0)
    args = parser.parse_args()

    run_self_improving_loop(
        starting_model_path=args.starting_model,
        wrapper_name=args.wrapper,
        timesteps_per_round=args.timesteps_per_round,
        max_rounds=args.max_rounds,
        min_rounds=args.min_rounds,
        target_mean_reward=args.target_mean_reward,
        target_max_std=args.target_max_std,
    )
