"""Host-owned GPU allocation for the bounded platform GRPO recipe."""

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    devices: str
    trainers: int
    colocate: bool
    description: str

    @property
    def gpu_count(self):
        return len(self.devices.split(","))

    @property
    def modes(self):
        return ["sync"] if self.colocate else ["sync", "async"]

    def public(self):
        return {
            "profile": self.name,
            "gpu_count": self.gpu_count,
            "modes": self.modes,
            "description": self.description,
        }


PROFILES = {
    "dedicated": TrainingProfile(
        "dedicated", "1,2,3", 2, False, "FSDP GRPO · 2 training GPUs + 1 SGLang rollout GPU; GPU 0 serves models."
    ),
    "single_gpu": TrainingProfile(
        "single_gpu", "0", 1, True, "FSDP GRPO · 1 GPU shared by training and SGLang rollout; synchronous mode only."
    ),
}


def current_profile():
    name = os.environ.get("MILES_PLATFORM_TRAINING_PROFILE", "dedicated")
    if name not in PROFILES:
        raise ValueError("MILES_PLATFORM_TRAINING_PROFILE must be dedicated or single_gpu")
    return PROFILES[name]


def job_profile(job):
    params = job["params"]
    if isinstance(params, str):
        params = json.loads(params)
    return PROFILES[params.get("training_profile", "dedicated")]
