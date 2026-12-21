import json

import pytest
from fastapi.testclient import TestClient

from miles_platform.api import create_app
from miles_platform.runtime import train, train_env
from miles_platform.store import Store
from miles_platform.training_config import current_profile, job_profile


def test_single_gpu_profile_is_explicit_and_rejects_async(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_PLATFORM_TRAINING_PROFILE", "single_gpu")
    store = Store(tmp_path / "control")
    client = TestClient(create_app(store))
    assert client.post("/api/login", json={"password": (store.root / "admin-password").read_text()}).status_code == 200
    state = client.get("/api/state").json()
    assert state["training"]["gpu_count"] == 1
    assert state["training"]["modes"] == ["sync"]
    assert client.post("/api/jobs", json={"name": "bad", "dataset_id": "ds", "mode": "async"}).status_code == 422
    assert train_env()["CUDA_VISIBLE_DEVICES"] == "0"


def test_profile_snapshot_preserves_legacy_gpu_accounting(monkeypatch):
    monkeypatch.setenv("MILES_PLATFORM_TRAINING_PROFILE", "single_gpu")
    assert current_profile().gpu_count == 1
    assert job_profile({"params": "{}"}).gpu_count == 3
    assert job_profile({"params": json.dumps({"training_profile": "single_gpu"})}).gpu_count == 1


def test_changed_profile_does_not_start_a_different_allocation(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_PLATFORM_TRAINING_PROFILE", "single_gpu")
    with pytest.raises(RuntimeError, match="changed after submission"):
        train(Store(tmp_path), {"params": "{}"})


def test_single_gpu_never_takes_a_live_deployment(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_PLATFORM_TRAINING_PROFILE", "single_gpu")
    store = Store(tmp_path)
    monkeypatch.setattr(store, "active", lambda: {"id": "active"})
    with pytest.raises(RuntimeError, match="no active serving deployments"):
        train(store, {"params": {"training_profile": "single_gpu"}})


def test_colocated_launcher_contract():
    from scripts.run_qwen3_0_6b_platform import ScriptArgs, _data_flags, _training_flags

    args = ScriptArgs(num_gpus_per_node=1, trainer_gpus=1, colocate=True)
    flags = _training_flags(args)
    assert "--colocate" in flags and "--rollout-num-gpus" not in flags
    assert flags[flags.index("--actor-num-gpus-per-node") + 1] == "1"
    assert "--no-save-optim" not in _data_flags(args)
    assert "--no-save-optim" in _data_flags(ScriptArgs(no_save_optim=True))
    with pytest.raises(ValueError, match="synchronous"):
        ScriptArgs(num_gpus_per_node=1, trainer_gpus=1, colocate=True, fully_async=True)
    with pytest.raises(ValueError, match="Reserve"):
        ScriptArgs(num_gpus_per_node=1, trainer_gpus=1)
