"""
Record a video of a trained model's episode.

Usage:
    python src/record_video.py --model models/round3_final.zip --out-dir media/videos --name walker_final
"""
import argparse
import os
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO


def record_episode(model_path: str, out_dir: str = "media/videos", name_prefix: str = "walker",
                    seed: int = 123):
    os.makedirs(out_dir, exist_ok=True)
    model = PPO.load(model_path)

    env = gym.make("BipedalWalker-v3", render_mode="rgb_array")
    env = RecordVideo(env, video_folder=out_dir, episode_trigger=lambda ep: True, name_prefix=name_prefix)

    obs, info = env.reset(seed=seed)
    done = False
    total_reward = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    env.close()

    print(f"Episode reward: {total_reward:.1f}")
    print(f"Video saved in {out_dir}/ with prefix '{name_prefix}'")
    return total_reward


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record a video of a trained BipedalWalker model.")
    parser.add_argument("--model", required=True, help="Path to the .zip model file")
    parser.add_argument("--out-dir", default="media/videos")
    parser.add_argument("--name", default="walker")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    record_episode(args.model, args.out_dir, args.name, args.seed)
