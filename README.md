# Teaching a Simulated Figure to Walk with Reinforcement Learning

A from-scratch reinforcement learning project: training a 2D bipedal agent to walk using **PPO (Proximal Policy Optimization)** in Gymnasium's `BipedalWalker-v3` environment, then iteratively refining the reward signal to push the learned gait from an energy-efficient shuffle toward something closer to genuine, upright stepping.

## Project summary

| Stage | Approach | Result (mean reward ± std, 10 episodes) |
|---|---|---|
| Baseline | Random, untrained agent | ~ -20 to -30 |
| Phase 1 | PPO, 1,000,000 steps, default reward | 245.0 ± 86.7 |
| Phase 2 | Self-improving loop, posture-shaped reward (10 rounds, auto-continuing) | **277.4 ± 1.9** (best round) |
| Phase 3 | Stricter reward (lift + stride bonuses) | Mixed / unstable (see Findings) |

**300+ is considered a strong, reliable walking score in this environment.**

## What this project covers

- Training a PPO agent with [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- Diagnosing and fixing a **catastrophic-forgetting / policy-collapse** pattern during training (reward would climb to ~270, crash, and relearn repeatedly)
- Using `EvalCallback` to reliably checkpoint the *best* policy seen during training, instead of naively using whatever the final training step happens to produce
- **Custom reward shaping**: three progressively more targeted reward wrappers (see `src/reward_wrappers.py`) designed to push the agent away from a low-effort drag/shuffle gait toward upright, human-like stepping
- A **self-improving training loop** (`src/continue_training.py`) that automatically continues training from its own best result, round after round, rather than retraining from scratch
- Building a **training-progress montage video** that visually compiles every checkpoint into one sped-up timelapse, showing the full learning journey

## Key finding: reward shaping is a balancing act

This is, to me, the most interesting part of the project. Each reward wrapper added more specific guidance toward a "better" gait:

1. **`PostureBonusWrapper`** (upright + alternating-leg contact) - clearly improved consistency (204±108 → 277±1.9 at its best round).
2. **`StrictWalkingWrapperV2`** (added a knee-lift bonus and a hip-separation/stride bonus on top) - intended to force genuinely lifted, separated steps instead of a drag. In practice, stacking this many competing reward terms made PPO training **less stable**, not more targeted - scores swung wildly round to round (see `media/phase3_training_plot.png`) instead of improving monotonically.

This matches a well-known lesson in applied RL: a more "correct-looking" reward function is not automatically easier to optimize. Each additional term changes the shape of the reward landscape, and more terms generally means more ways for the optimizer to get pulled in conflicting directions. The honest result of Phase 3 - instability rather than a clean win - is left in this repo deliberately, rather than only showcasing the successful Phase 2 result.

## Repo structure

```
bipedal-walker-rl/
├── README.md
├── requirements.txt
├── src/
│   ├── train.py              # Phase 1: initial PPO training with checkpointing + best-model tracking
│   ├── continue_training.py  # Phase 2/3: self-improving multi-round training loop
│   ├── reward_wrappers.py    # Custom reward-shaping wrappers
│   ├── evaluate.py           # Evaluate a saved model's true score
│   ├── record_video.py       # Record a video of a trained model
│   └── build_montage.py      # Build a training-progress montage video
├── models/                   # Saved checkpoints (gitignored by default - see .gitignore)
└── media/                    # Videos, plots, GIFs for this README
```

## Running it yourself

```bash
pip install -r requirements.txt

# Phase 1: train from scratch (~1-2 hours on CPU)
python src/train.py

# Phase 2: continue training with posture-shaped reward, self-improving loop
python src/continue_training.py --starting-model models/best_model_phase1/best_model.zip --wrapper posture

# Evaluate any saved model
python src/evaluate.py --model models/self_improving/round3_final.zip

# Record a video of a trained model
python src/record_video.py --model models/self_improving/round3_final.zip --name walker_final

# Build a progress montage from Phase 1 checkpoints
python src/build_montage.py --checkpoints-dir models/checkpoints_phase1
```

## Tech stack

- [Gymnasium](https://gymnasium.farama.org/) (`BipedalWalker-v3`)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) (PPO)
- [MoviePy](https://zulko.github.io/moviepy/) for video montage generation
- PyTorch (via Stable-Baselines3)

## Possible next steps

- Simplify `StrictWalkingWrapperV2` to a single, cleaner signal (e.g. stride separation alone) to test whether fewer competing reward terms produces more stable training
- Try `BipedalWalkerHardcore-v3` (obstacles, stumps, gaps), using the Phase 2 model as a transfer-learning starting point
- Compare PPO against another algorithm (e.g. SAC) on the same reward setup
