"""
Evaluate a trained model's TRUE score on the plain, unshaped environment.

Usage:
    python src/evaluate.py --model models/round3_final.zip --episodes 10
"""
import argparse
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy


def evaluate_model(model_path: str, n_episodes: int = 10, seed: int = None):
    env = gym.make("BipedalWalker-v3")
    model = PPO.load(model_path)
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=n_episodes)
    env.close()
    print(f"Model: {model_path}")
    print(f"Mean reward over {n_episodes} episodes: {mean_reward:.1f} +/- {std_reward:.1f}")
    print("(300+ = walks well and consistently. Large +/- = inconsistent, sometimes falling.)")
    return mean_reward, std_reward


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained BipedalWalker model.")
    parser.add_argument("--model", required=True, help="Path to the .zip model file")
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    evaluate_model(args.model, args.episodes)
