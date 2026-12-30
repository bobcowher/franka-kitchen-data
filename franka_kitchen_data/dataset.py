import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from franka_kitchen_data import frames

# 1 is the original dataset, which has no version field; 2 adds finished_tasks, qpos and exclude_action.
SCHEMA_VERSION = 2


def done_labels(shard, task):
    """Done per frame for a prompt asking for task, from an opened shard of either version. Never reads qpos."""
    name = task.replace(" ", "_")
    if name == str(shard["task_name"]):
        return shard["done"].astype(bool)
    finished = shard["finished_tasks"] if "finished_tasks" in shard.files else []
    return np.full(len(shard["done"]), name in finished)


class DatasetShard():
    """One collection run's worth of VLA transitions, saved as its own file.

    Overrunning max_size raises rather than wrapping: a shard is a single
    episode, and a ring buffer would corrupt it instead of ageing out old data.

    Frames go in HWC, straight off the renderer. Do not record through
    ObsReshapeWrapper -- it hands out the reduced training size, not the
    render size the arena is built for.

    Measured over 104 microwave demos: 509 KiB per timestep, 59 steps per demo,
    3.2 GB. Demo length drives the total, not the task count.

    No next_state is stored. Behavior cloning never reads it, and within a shard
    it is an exact duplicate of the following row.
    """

    def __init__(self, max_size, image_size, n_actions, task_name,
                 task_description, finished_tasks=(), n_joints=9, n_qpos=30):
        self.mem_size = max_size
        self.mem_ctr = 0
        self.task_name = task_name
        self.task_description = task_description
        self.finished_tasks = [task.replace(" ", "_") for task in finished_tasks]
        self.done_source = "press"
        self.qpos_memory = np.zeros((self.mem_size, n_qpos))
        self.exclude_action_memory = np.zeros(self.mem_size, dtype=bool)
        self.camera_scene_memory = np.zeros(
            (self.mem_size, image_size, image_size, 3), dtype=np.uint8)
        self.joint_pos_memory = np.zeros((self.mem_size, n_joints), dtype=np.float32)
        self.joint_vel_memory = np.zeros((self.mem_size, n_joints), dtype=np.float32)
        self.action_memory = np.zeros((self.mem_size, n_actions))
        self.reward_memory = np.zeros(self.mem_size)
        self.terminal_memory = np.zeros(self.mem_size, dtype=bool)

    def __len__(self):
        return self.mem_ctr

    def store_transition(self, state, action, reward, done, qpos, exclude_action=False):
        if self.mem_ctr >= self.mem_size:
            raise ValueError(
                f"shard is full at {self.mem_size} steps. Raise max_size to match "
                f"max_episode_steps, or the episode is running longer than expected.")

        index = self.mem_ctr

        self.camera_scene_memory[index] = state["camera_scene"]
        self.joint_pos_memory[index] = state["joint_pos"]
        self.joint_vel_memory[index] = state["joint_vel"]
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.terminal_memory[index] = done
        self.qpos_memory[index] = qpos
        self.exclude_action_memory[index] = exclude_action

        self.mem_ctr += 1

    def save_to_csv(self):

        date_formatted = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

        directory = f'dataset/{self.task_name}'
        filename = f'{directory}/shard_{date_formatted}.npz'

        os.makedirs(directory, exist_ok=True)

        if os.path.exists(filename):
            raise FileExistsError(
                f"{filename} already exists. Shard names are second-resolution, "
                f"so this shard would overwrite one saved in the same second.")

        # savez_compressed leaves an invalid zip for the ~1s it runs, so write to
        # a temp name and os.replace it into place. A reader then sees the whole
        # shard or no file, which makes it safe to load a directory while a
        # collection run is still appending to it.
        tmp = f'{filename}.tmp'
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh,
                     schema_version=SCHEMA_VERSION,
                     finished_tasks=np.array(self.finished_tasks, dtype=str),
                     done_source=self.done_source,
                     qpos=self.qpos_memory[:self.mem_ctr],
                     exclude_action=self.exclude_action_memory[:self.mem_ctr],
                     task_name=self.task_name,
                     task_description=self.task_description,
                     camera_scene=self.camera_scene_memory[:self.mem_ctr],
                     joint_pos=self.joint_pos_memory[:self.mem_ctr],
                     joint_vel=self.joint_vel_memory[:self.mem_ctr],
                     action=self.action_memory[:self.mem_ctr],
                     reward=self.reward_memory[:self.mem_ctr],
                     done=self.terminal_memory[:self.mem_ctr])
        os.replace(tmp, filename)

        print("-" * 20)
        print(f"Saved {filename} ({self.mem_ctr} steps, "
              f"{os.path.getsize(filename) / 1e6:.1f} MB)")
        print("-" * 20)


# Inflate and resize both release the GIL, so threads scale here where they
# normally would not. Measured 8x on 32 cores, flat past 16.
WORKERS = min(16, os.cpu_count() or 1)


def _open(filename):
    """np.load, but say which shard is bad rather than raising from zipfile."""
    try:
        return np.load(filename)
    except Exception as e:
        raise ValueError(
            f"{filename} could not be read ({type(e).__name__}). A shard left "
            f"half-written by a killed collector looks like this; delete it.") from e


class Dataset():
    """Demonstrations loaded off disk and sampled in batches for behavior cloning.

    The arenas mirror the observation space in gym_robotics_custom.py, so a
    policy written against the live env works unchanged on the dataset.

    load_data raises rather than growing past max_size, so a directory holding
    more than you planned for is an error instead of a machine that swaps.

    Shards are archived at 896 and reduced to image_size on the way in, which is
    the lever that keeps a large dataset in memory: a step costs 2.30 MiB at 896,
    768 KiB at 512, 588 KiB at 448, 147 KiB at 224, 48 KiB at 128.
    """

    def __init__(self, max_size, image_size, n_actions, n_joints, joint_offset=0.0):
        self.mem_size = max_size
        # Per-joint half-width of a uniform offset added to each sampled joint reading, so the policy tolerates zeroing error.
        self.joint_offset = joint_offset
        self.mem_ctr = 0
        self.camera_scene_memory = np.zeros(
            (self.mem_size, image_size, image_size, 3), dtype=np.uint8)
        self.joint_pos_memory = np.zeros((self.mem_size, n_joints), dtype=np.float32)
        self.action_memory = np.zeros((self.mem_size, n_actions))
        self.terminal_memory = np.zeros(self.mem_size, dtype=bool)
        self.task_description_memory = np.zeros(self.mem_size, dtype=object)
        # Row index one past the last step of each step's episode; action chunks must not cross it.
        self.episode_end_memory = np.zeros(self.mem_size, dtype=np.int64)
        # False for done and fumble frames in version 2 shards, which stay out of the action loss.
        self.action_ok_memory = np.ones(self.mem_size, dtype=bool)

    def load_data(self, path, jitter=None):
        """Load every npz shard under path, recursively, plus jitter.copies re-rendered copies of each if jitter is given."""
        start = time.time()
        print(f"Loading data from {path}...")

        files = sorted(glob.glob(os.path.join(path, '**', '*.npz'), recursive=True))

        if not files:
            print(f"No npz files found under {path}")
            return

        copies = jitter.copies if jitter is not None else 0
        # Counted first, so an oversized directory or a shard jitter can't replay fails before anything is written.
        steps_per_file = []
        for filename in files:
            data = _open(filename)
            if copies and 'qpos' not in data:
                raise ValueError(f"{filename} has no qpos; camera jitter needs version 2 shards.")
            steps_per_file.append(len(data['action']))
        total = sum(steps_per_file) * (copies + 1)

        if self.mem_ctr + total > self.mem_size:
            raise ValueError(
                f"{path} holds {sum(steps_per_file)} steps across {len(files)} shards, {total} rows with {copies} "
                f"jittered copies, but this Dataset was built for {self.mem_size} and has {self.mem_ctr} already. "
                f"Raise max_size to at least {self.mem_ctr + total} "
                f"({(self.mem_ctr + total) * self.camera_scene_memory[0].nbytes / 1e9:.1f} GB of frames) or point at a "
                f"smaller directory.")

        index = self.mem_ctr
        episodes = []  # (first row, qpos) of each shard, for the jittered copies
        # pool.map keeps input order, which is what lines results up with the counts.
        with ThreadPoolExecutor(WORKERS) as pool:
            loaded = pool.map(self._read, files)

            for camera, data in loaded:
                episodes.append((index, data['qpos'] if copies else None))
                index = self._store(index, camera, data)

        for copy in range(copies):
            for first, qpos in episodes:
                index = self._copy_episode(index, first, jitter.render_episode(qpos))
            print(f"Camera jitter copy {copy + 1}/{copies}: {index} rows, {time.time() - start:.0f}s", flush=True)

        self.mem_ctr = index

        elapsed = time.time() - start

        print(f"Loaded {total} rows from {path} in {elapsed:.1f}s, {self.mem_ctr} in all")

    def _copy_episode(self, index, first, camera):
        """Write the episode starting at row first again at index, with new frames; return the row one past it."""
        end = index + len(camera)
        for arena in (self.joint_pos_memory, self.action_memory, self.terminal_memory,
                      self.task_description_memory, self.action_ok_memory):
            arena[index:end] = arena[first:first + len(camera)]
        self.camera_scene_memory[index:end] = camera
        self.episode_end_memory[index:end] = end  # each shard is one episode
        return end

    def _store(self, index, camera, data):
        """Write one episode at index and return the row one past it."""
        end = index + len(camera)
        self.camera_scene_memory[index:end] = camera
        self.joint_pos_memory[index:end] = data['joint_pos']
        self.action_memory[index:end] = data['action']
        self.terminal_memory[index:end] = data['done']
        self.task_description_memory[index:end] = str(data['task_description'])
        self.episode_end_memory[index:end] = end  # each shard is one episode
        done = data['done'].astype(bool)
        if 'schema_version' in data:
            self.action_ok_memory[index:end] = ~(done | data['exclude_action'].astype(bool))
        return end

    def _read(self, filename):
        """Decompress one shard and reduce its frames, on a worker thread.

        Resizing here rather than in the caller keeps the expensive half
        parallel and frees the full-size frames sooner.
        """
        data = _open(filename)
        try:
            camera = frames.resize(data['camera_scene'],
                                   self.camera_scene_memory.shape[1])
        except ValueError as e:
            # resize only sees an array, so it cannot name the odd shard.
            raise ValueError(f"{filename}: {e}") from None
        return camera, data

    def sample_batch(self, batch_size, chunk_size=1):
        """Random usable steps, each with the chunk_size actions starting there. action_mask is False where a chunk runs past its episode or into frames kept out of the action loss."""
        # Done frames are drawn too, for the done head; action_mask keeps their actions out of the action loss.
        usable = self.action_ok_memory[:self.mem_ctr] | self.terminal_memory[:self.mem_ctr]
        batch = np.random.choice(np.flatnonzero(usable), batch_size)
        episode_end = self.episode_end_memory[batch][:, None]
        steps = batch[:, None] + np.arange(chunk_size)  # (batch, chunk) rows of the actions to predict
        action_mask = steps < episode_end
        steps = np.minimum(steps, episode_end - 1)  # masked steps still need a valid row to read
        action_mask &= self.action_ok_memory[steps]

        joints = self.joint_pos_memory[batch]
        state = {
            # NHWC uint8, which is what the VLM processor takes as-is.
            "camera_scene": self.camera_scene_memory[batch],
            "joint_pos": (joints + np.random.uniform(-self.joint_offset, self.joint_offset, joints.shape)).astype(np.float32),
            "row": batch,
        }

        return (state,
                self.action_memory[steps],  # (batch, chunk, actions)
                action_mask,
                # Task description text, not the id: the VLM reads the instruction.
                list(self.task_description_memory[batch]))

    def joint_bounds(self):
        """Per-joint (min, max) over all loaded rows, for normalizing joint readings into prompt bins."""
        if self.mem_ctr == 0:
            raise ValueError("Cannot compute joint_bounds before load_data has loaded any rows.")
        joints = self.joint_pos_memory[:self.mem_ctr]
        return joints.min(axis=0), joints.max(axis=0)
