"""A deterministic mock arm + teleop for driving the real `lerobot-record` with no hardware.

Every observation is a pure function of a counter n (one step per get_observation),
so the checker can regenerate the exact input of any recorded frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LAST_N = {"n": -1}


def state_of(n: int) -> list[float]:
    return [float(np.float32(30.0 * math.sin(0.05 * n + k))) for k in range(len(JOINTS))]


def action_of(n: int) -> list[float]:
    return [float(np.float32(25.0 * math.cos(0.04 * n + 0.5 * k))) for k in range(len(JOINTS))]


def image_of(n: int, cam: int, h: int, w: int) -> np.ndarray:
    """Frame n of camera `cam`: a gradient, a moving bar and a frame-coded stripe."""
    y = np.arange(h, dtype=np.int32)[:, None]
    x = np.arange(w, dtype=np.int32)[None, :]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = ((x * 255) // max(w - 1, 1) + 37 * cam) % 256
    img[..., 1] = ((y * 255) // max(h - 1, 1) + 3 * n) % 256
    img[..., 2] = (90 + 60 * cam) % 256
    bar = (n * 3) % w
    img[:, max(bar - 4, 0) : bar + 4, :] = (255, 255, 255)
    for b in range(10):  # frame number in binary, 10 blocks of 8 px along the bottom
        if (n >> b) & 1:
            img[h - 8 :, b * 8 : b * 8 + 8, :] = (0, 0, 0)
    return img


@RobotConfig.register_subclass("crash_mock")
@dataclass
class CrashMockConfig(RobotConfig):
    width: int = 128
    height: int = 96
    num_cameras: int = 1


class CrashMock(Robot):
    config_class = CrashMockConfig
    name = "crash_mock"

    def __init__(self, config: CrashMockConfig):
        super().__init__(config)
        self.config = config
        self._connected = False
        self.n = -1
        self.cameras = {f"cam{i}": None for i in range(config.num_cameras)}

    @property
    def observation_features(self) -> dict:
        ft: dict = {f"{j}.pos": float for j in JOINTS}
        for c in self.cameras:
            ft[c] = (self.config.height, self.config.width, 3)
        return ft

    @property
    def action_features(self) -> dict:
        return {f"{j}.pos": float for j in JOINTS}

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        self._connected = True

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_observation(self) -> dict:
        self.n += 1
        LAST_N["n"] = self.n
        obs: dict = {f"{j}.pos": v for j, v in zip(JOINTS, state_of(self.n), strict=True)}
        for i, c in enumerate(self.cameras):
            obs[c] = image_of(self.n, i, self.config.height, self.config.width)
        return obs

    def send_action(self, action: dict) -> dict:
        return action

    def disconnect(self) -> None:
        self._connected = False


@TeleoperatorConfig.register_subclass("crash_mock_teleop")
@dataclass
class CrashMockTeleopConfig(TeleoperatorConfig):
    pass


class CrashMockTeleop(Teleoperator):
    config_class = CrashMockTeleopConfig
    name = "crash_mock_teleop"

    def __init__(self, config: CrashMockTeleopConfig):
        super().__init__(config)
        self._connected = False

    @property
    def action_features(self) -> dict:
        return {f"{j}.pos": float for j in JOINTS}

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        self._connected = True

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict:
        # tied to the observation of the same loop step, so it is reproducible from n
        return {f"{j}.pos": v for j, v in zip(JOINTS, action_of(LAST_N["n"]), strict=True)}

    def send_feedback(self, feedback: dict) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False
