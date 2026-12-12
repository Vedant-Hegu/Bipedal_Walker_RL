"""
Build a training-progress montage video from a set of checkpoints.

Loads each checkpoint, records one labeled episode per checkpoint, and
stitches them all into a single sped-up video. Writes each clip to disk
immediately (rather than holding all clips in memory at once) to avoid
out-of-memory crashes on long montages.

Usage:
    python src/build_montage.py --checkpoints-dir models/checkpoints_phase1 \
        --pattern "ckpt_*_steps.zip" --out media/full_progress_montage.mp4
"""
import argparse
import glob
import os
import re
import gc
import numpy as np
import gymnasium as gym
from PIL import Image, ImageDraw
from stable_baselines3 import PPO

try:
    from moviepy import ImageSequenceClip, concatenate_videoclips, VideoFileClip
except ImportError:  # older moviepy API
    from moviepy.editor import ImageSequenceClip, concatenate_videoclips, VideoFileClip


def annotate_frame(frame, label_lines):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (320, 20 + 20 * len(label_lines))], fill=(0, 0, 0))
    y = 5
    for line in label_lines:
        draw.text((10, y), line, fill=(255, 255, 0))
        y += 20
    return np.array(img)


def extract_steps(fname: str) -> int:
    match = re.search(r"(\d+)_steps", fname)
    return int(match.group(1)) if match else 0


def save_clip_to_disk(frames, label_lines, out_path, fps=50):
    annotated = [annotate_frame(f, label_lines) for f in frames]
    clip = ImageSequenceClip(annotated, fps=fps)
    clip.write_videofile(out_path, fps=fps, logger=None)
    clip.close()
    del annotated, clip
    gc.collect()


def build_montage(checkpoints_dir: str, pattern: str, out_path: str, clips_tmp_dir: str = "media/_montage_clips",
                   max_steps_per_clip: int = 400, clip_fps: int = 50, speed_scale: float = 2.0):
    os.makedirs(clips_tmp_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    checkpoint_files = sorted(glob.glob(os.path.join(checkpoints_dir, pattern)), key=extract_steps)
    print(f"Found {len(checkpoint_files)} checkpoints.")

    clip_paths = []
    record_env = gym.make("BipedalWalker-v3", render_mode="rgb_array")

    for idx, ckpt_path in enumerate(checkpoint_files):
        step_count = extract_steps(ckpt_path)
        model = PPO.load(ckpt_path)
        obs, info = record_env.reset(seed=123)
        frames = []
        total_reward = 0.0
        terminated = False
        for i in range(max_steps_per_clip):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = record_env.step(action)
            total_reward += reward
            frames.append(record_env.render())
            if terminated or truncated:
                break

        status = "fell" if terminated else "ongoing"
        out_clip_path = f"{clips_tmp_dir}/clip_{idx:03d}.mp4"
        save_clip_to_disk(frames, [f"Step: {step_count:,}", f"Reward: {total_reward:.1f} ({status})"],
                           out_clip_path, fps=clip_fps)
        clip_paths.append(out_clip_path)
        del frames
        print(f"  checkpoint @ {step_count:,} steps -> reward {total_reward:.1f} ({status})")

    record_env.close()

    print(f"\nStitching {len(clip_paths)} clips...")
    loaded_clips = [VideoFileClip(p) for p in clip_paths]
    full_montage = concatenate_videoclips(loaded_clips)
    try:
        fast_montage = full_montage.with_speed_scaled(speed_scale)
    except AttributeError:
        fast_montage = full_montage.speedx(speed_scale)
    fast_montage.write_videofile(out_path, fps=clip_fps)

    for c in loaded_clips:
        c.close()
    print(f"Montage saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a sped-up training-progress montage video.")
    parser.add_argument("--checkpoints-dir", required=True)
    parser.add_argument("--pattern", default="ckpt_*_steps.zip")
    parser.add_argument("--out", default="media/full_progress_montage.mp4")
    args = parser.parse_args()
    build_montage(args.checkpoints_dir, args.pattern, args.out)
