import numpy as np
import pytest

from franka_kitchen_data import frames
from franka_kitchen_data.camera_jitter import CameraJitter
from franka_kitchen_data.dataset import Dataset, DatasetShard


def write_shard(task_name, steps, done_from, exclude=()):
    """Record a synthetic episode through the collector's writer, so the reader is tested against the real format."""
    shard = DatasetShard(steps, frames.RENDER_SIZE, 9, task_name, task_name.replace("_", " "))
    for t in range(steps):
        state = {"camera_scene": np.full((frames.RENDER_SIZE, frames.RENDER_SIZE, 3), t, dtype=np.uint8),
                 "joint_pos": np.full(9, t, dtype=np.float32),
                 "joint_vel": np.zeros(9, dtype=np.float32)}
        shard.store_transition(state, np.full(9, t), 0.0, t >= done_from, np.zeros(30), t in exclude)
    shard.save_to_csv()


@pytest.fixture
def shards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the writer saves under ./dataset
    write_shard("hinge_cabinet", 4, done_from=3, exclude=(1,))
    write_shard("microwave", 5, done_from=3)
    return tmp_path / "dataset"


def test_round_trip(shards):
    data = Dataset(max_size=20, image_size=224, n_actions=9, n_joints=9)
    data.load_data(str(shards))
    assert data.mem_ctr == 9
    assert data.camera_scene_memory.shape[1:] == (224, 224, 3)
    # Sorted paths put hinge_cabinet first: rows 0-3, then microwave 4-8.
    assert list(data.episode_end_memory[:9]) == [4] * 4 + [9] * 5
    assert list(data.task_description_memory[:9]) == ["hinge cabinet"] * 4 + ["microwave"] * 5
    assert list(data.action_ok_memory[:9]) == [True, False, True, False, True, True, True, False, False]
    assert np.array_equal(data.action_memory[4:9, 0], np.arange(5))


def test_oversized_directory_raises(shards):
    data = Dataset(max_size=8, image_size=224, n_actions=9, n_joints=9)
    with pytest.raises(ValueError, match="Raise max_size to at least 9"):
        data.load_data(str(shards))
    assert data.mem_ctr == 0


def test_chunks_stop_at_episode_end(shards):
    data = Dataset(max_size=20, image_size=224, n_actions=9, n_joints=9)
    data.load_data(str(shards))
    state, actions, mask, _ = data.sample_batch(200, chunk_size=3)
    rows = state["row"]
    steps = rows[:, None] + np.arange(3)
    assert not mask[steps >= data.episode_end_memory[rows][:, None]].any()
    assert actions.shape == (200, 3, 9)


def test_jitter_copies_rows(shards):
    jitter = CameraJitter(copies=1, image_size=224, seed=0)
    data = Dataset(max_size=18, image_size=224, n_actions=9, n_joints=9)
    data.load_data(str(shards), jitter=jitter)
    jitter.close()
    assert data.mem_ctr == 18
    # A copy keeps its source's labels and gets its own episode boundary.
    assert np.array_equal(data.action_memory[9:18], data.action_memory[:9])
    assert list(data.episode_end_memory[9:18]) == [13] * 4 + [18] * 5


def test_joint_bounds(shards):
    data = Dataset(max_size=20, image_size=224, n_actions=9, n_joints=9)
    with pytest.raises(ValueError, match="before load_data"):
        data.joint_bounds()
    data.load_data(str(shards))
    lo, hi = data.joint_bounds()
    assert np.array_equal(lo, np.zeros(9, dtype=np.float32))
    assert np.array_equal(hi, np.full(9, 4.0, dtype=np.float32))
