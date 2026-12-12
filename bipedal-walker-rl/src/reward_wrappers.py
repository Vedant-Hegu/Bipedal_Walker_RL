"""
Custom reward wrappers for BipedalWalker-v3.

These wrappers shape the reward signal on top of the environment's built-in
reward, to push the learned policy toward specific qualities (speed, posture,
genuine stepping) that the base environment doesn't explicitly reward.

Observation vector reference (BipedalWalker-v3, 24 values):
  obs[0]  = hull angle
  obs[1]  = hull angular velocity
  obs[2]  = horizontal velocity
  obs[3]  = vertical velocity
  obs[4]  = hip_1 angle
  obs[5]  = hip_1 speed
  obs[6]  = knee_1 angle
  obs[7]  = knee_1 speed
  obs[8]  = leg_1 ground contact (0 or 1)
  obs[9]  = hip_2 angle
  obs[10] = hip_2 speed
  obs[11] = knee_2 angle
  obs[12] = knee_2 speed
  obs[13] = leg_2 ground contact (0 or 1)
  obs[14:24] = 10 lidar readings
"""
import gymnasium as gym


class SpeedBonusWrapper(gym.Wrapper):
    """Rewards forward speed specifically, not just forward progress, to push
    the agent away from a maximally energy-efficient (slow) gait."""

    def __init__(self, env, speed_weight: float = 2.0):
        super().__init__(env)
        self.speed_weight = speed_weight

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        horizontal_velocity = obs[2]
        speed_bonus = self.speed_weight * max(horizontal_velocity, 0.0)
        new_reward = reward + speed_bonus
        info["base_reward"] = reward
        info["speed_bonus"] = speed_bonus
        return obs, new_reward, terminated, truncated, info


class PostureBonusWrapper(gym.Wrapper):
    """Rewards standing upright and alternating ground contact between legs,
    pushing away from a dragging/shuffling gait toward something closer to
    real stepping."""

    def __init__(self, env, upright_weight: float = 1.5, alternating_weight: float = 1.0,
                 speed_weight: float = 1.0):
        super().__init__(env)
        self.upright_weight = upright_weight
        self.alternating_weight = alternating_weight
        self.speed_weight = speed_weight

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        hull_angle = obs[0]
        horizontal_velocity = obs[2]
        leg1_contact, leg2_contact = obs[8], obs[13]

        upright_bonus = self.upright_weight * max(0.0, 1.0 - abs(hull_angle) * 5.0)
        alternating_bonus = self.alternating_weight if (leg1_contact != leg2_contact) else 0.0
        speed_bonus = self.speed_weight * max(horizontal_velocity, 0.0)

        new_reward = reward + upright_bonus + alternating_bonus + speed_bonus
        return obs, new_reward, terminated, truncated, info


class StrictWalkingWrapperV2(gym.Wrapper):
    """
    A stricter attempt at rewarding genuine human-like stepping:
      - Upright bonus: squared penalty against hull tilt (sharper gradient
        than PostureBonusWrapper's linear version)
      - Lift bonus: only given when one leg is bent and lifted (swing phase,
        sustained for several consecutive steps) WHILE the other leg is
        firmly planted (true single-leg stance) - this specifically rules out
        both a shallow drag and a "hop with both feet off the ground" exploit
      - Stride bonus: rewards the two hips being genuinely spread apart
        (a real step), which is harder to fake than contact-switching alone
      - Speed bonus: still rewards forward progress

    Project note: in practice, stacking this many competing reward terms made
    PPO training noticeably less stable (see README for the actual results
    and discussion). Kept here as a documented, working example of reward
    shaping - and as an honest illustration of a real failure mode in RL
    reward design (over-engineering the reward can hurt more than it helps).
    """

    def __init__(self, env, upright_weight: float = 2.5, lift_weight: float = 2.0,
                 stride_weight: float = 2.0, speed_weight: float = 1.0,
                 min_swing_steps: int = 5, knee_bend_threshold: float = 0.6,
                 min_stride_separation: float = 0.4):
        super().__init__(env)
        self.upright_weight = upright_weight
        self.lift_weight = lift_weight
        self.stride_weight = stride_weight
        self.speed_weight = speed_weight
        self.min_swing_steps = min_swing_steps
        self.knee_bend_threshold = knee_bend_threshold
        self.min_stride_separation = min_stride_separation
        self._swing_counter = {1: 0, 2: 0}

    def reset(self, **kwargs):
        self._swing_counter = {1: 0, 2: 0}
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        hull_angle = obs[0]
        horizontal_velocity = obs[2]
        hip1_angle, knee1_angle, leg1_contact = obs[4], obs[6], obs[8]
        hip2_angle, knee2_angle, leg2_contact = obs[9], obs[11], obs[13]

        upright_bonus = self.upright_weight * max(0.0, 1.0 - (hull_angle ** 2) * 8.0)

        self._swing_counter[1] = 0 if leg1_contact else self._swing_counter[1] + 1
        self._swing_counter[2] = 0 if leg2_contact else self._swing_counter[2] + 1

        lift_bonus = 0.0
        if (leg1_contact == 0 and leg2_contact == 1 and abs(knee1_angle) > self.knee_bend_threshold
                and self._swing_counter[1] >= self.min_swing_steps):
            lift_bonus += self.lift_weight
        if (leg2_contact == 0 and leg1_contact == 1 and abs(knee2_angle) > self.knee_bend_threshold
                and self._swing_counter[2] >= self.min_swing_steps):
            lift_bonus += self.lift_weight

        hip_separation = abs(hip1_angle - hip2_angle)
        stride_bonus = self.stride_weight if hip_separation > self.min_stride_separation else 0.0

        speed_bonus = self.speed_weight * max(horizontal_velocity, 0.0)
        new_reward = reward + upright_bonus + lift_bonus + stride_bonus + speed_bonus
        return obs, new_reward, terminated, truncated, info
