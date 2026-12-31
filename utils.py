# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import numpy as np
import torch.nn as nn
import gym
import os
from collections import deque
import random


class eval_mode(object):
    def __init__(self, *models):
        self.models = models

    def __enter__(self):
        self.prev_states = []
        for model in self.models:
            self.prev_states.append(model.training)
            model.train(False)

    def __exit__(self, *args):
        for model, state in zip(self.models, self.prev_states):
            model.train(state)
        return False


def soft_update_params(net, target_net, tau):
    for param, target_param in zip(net.parameters(), target_net.parameters()):
        target_param.data.copy_(
            tau * param.data + (1 - tau) * target_param.data
        )


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def module_hash(module):
    result = 0
    for tensor in module.state_dict().values():
        result += tensor.sum().item()
    return result


def make_dir(dir_path):
    try:
        os.mkdir(dir_path)
    except OSError:
        pass
    return dir_path


def preprocess_obs(obs, bits=5):
    """Preprocessing image, see https://arxiv.org/abs/1807.03039."""
    bins = 2**bits
    assert obs.dtype == torch.float32
    if bits < 8:
        obs = torch.floor(obs / 2**(8 - bits))
    obs = obs / bins
    obs = obs + torch.rand_like(obs) / bins
    obs = obs - 0.5
    return obs


class ReplayBuffer(object):
    """Buffer to store environment transitions."""
    def __init__(self, obs_shape, action_shape, capacity, batch_size, device):
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device

        # the proprioceptive obs is stored as float32, pixels obs as uint8
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8

        self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.k_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.curr_rewards = np.empty((capacity, 1), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)

        self.idx = 0
        self.last_save = 0
        self.full = False

    def add(self, obs, action, curr_reward, reward, next_obs, done):
        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.curr_rewards[self.idx], curr_reward)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.not_dones[self.idx], not done)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, k=False):
        idxs = np.random.randint(
            0, self.capacity if self.full else self.idx, size=self.batch_size
        )

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        curr_rewards = torch.as_tensor(self.curr_rewards[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(
            self.next_obses[idxs], device=self.device
        ).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        if k:
            return obses, actions, rewards, next_obses, not_dones, torch.as_tensor(self.k_obses[idxs], device=self.device)
        return obses, actions, curr_rewards, rewards, next_obses, not_dones

    def save(self, save_dir):
        if self.idx == self.last_save:
            return
        path = os.path.join(save_dir, '%d_%d.pt' % (self.last_save, self.idx))
        payload = [
            self.obses[self.last_save:self.idx],
            self.next_obses[self.last_save:self.idx],
            self.actions[self.last_save:self.idx],
            self.rewards[self.last_save:self.idx],
            self.curr_rewards[self.last_save:self.idx],
            self.not_dones[self.last_save:self.idx]
        ]
        self.last_save = self.idx
        torch.save(payload, path)

    def load(self, save_dir):
        chunks = os.listdir(save_dir)
        chucks = sorted(chunks, key=lambda x: int(x.split('_')[0]))
        for chunk in chucks:
            start, end = [int(x) for x in chunk.split('.')[0].split('_')]
            path = os.path.join(save_dir, chunk)
            payload = torch.load(path)
            assert self.idx == start
            self.obses[start:end] = payload[0]
            self.next_obses[start:end] = payload[1]
            self.actions[start:end] = payload[2]
            self.rewards[start:end] = payload[3]
            self.curr_rewards[start:end] = payload[4]
            self.not_dones[start:end] = payload[5]
            self.idx = end


class FrameReplayBuffer(object):
    """Replay buffer for stacked pixel observations that stores each frame once.

    Returns the same batches as ReplayBuffer, but keeps one new frame per step
    instead of three full frame stacks. Every transition remembers which
    frame_stack + 1 frames it is made of; obs and next_obs are rebuilt from them
    when sampling. It has no k_obses (needed by the inverse decoder), save or load.
    """
    def __init__(self, obs_shape, action_shape, capacity, batch_size, device, frame_stack):
        assert len(obs_shape) == 3 and obs_shape[0] % frame_stack == 0
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device
        self.frame_stack = frame_stack
        self.obs_shape = tuple(obs_shape)
        self.channels = obs_shape[0] // frame_stack

        # each episode start needs frame_stack additional frames: leave some room.
        # If episodes are so short that it is not enough, the oldest transitions
        # are dropped a bit earlier (see _add_frame).
        self.frame_capacity = capacity + capacity // 50 + 4 * frame_stack
        self.frames = np.empty(
            (self.frame_capacity, self.channels, *obs_shape[1:]), dtype=np.uint8
        )
        self.num_frames = 0  # frames written so far, never wraps

        # absolute numbers of the frames of each transition, oldest first
        self.frame_ids = np.empty((capacity, frame_stack + 1), dtype=np.int64)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.curr_rewards = np.empty((capacity, 1), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)

        self.idx = 0
        self.size = 0
        self.last_obs = None  # next_obs of the last transition and its frames
        self.last_ids = None

    def _add_frame(self, frame):
        np.copyto(self.frames[self.num_frames % self.frame_capacity], frame)
        self.num_frames += 1
        # forget the transitions whose oldest frame has just been overwritten
        oldest_frame = self.num_frames - self.frame_capacity
        while self.size > 0 and self.frame_ids[self.idx - self.size, 0] < oldest_frame:
            self.size -= 1
        return self.num_frames - 1

    def add(self, obs, action, curr_reward, reward, next_obs, done):
        c = self.channels
        if not np.array_equal(next_obs[:-c], obs[c:]):
            raise ValueError('next_obs must be obs shifted by one frame')

        if self.last_obs is not None and np.array_equal(obs, self.last_obs):
            ids = self.last_ids
        else:  # new episode: none of the frames of obs is stored yet
            ids = [self._add_frame(obs[i * c:(i + 1) * c]) for i in range(self.frame_stack)]
        ids = ids + [self._add_frame(next_obs[-c:])]

        self.frame_ids[self.idx] = ids
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.curr_rewards[self.idx], curr_reward)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.not_dones[self.idx], not done)

        self.last_obs = next_obs.copy()
        self.last_ids = ids[1:]
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _stack(self, ids):
        frames = self.frames[ids % self.frame_capacity]
        frames = frames.reshape(len(ids), *self.obs_shape)
        return torch.as_tensor(frames, device=self.device).float()

    def sample(self):
        idxs = np.random.randint(0, self.size, size=self.batch_size)
        if self.size < self.capacity:
            idxs = (self.idx - self.size + idxs) % self.capacity

        ids = self.frame_ids[idxs]
        obses = self._stack(ids[:, :-1])
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        curr_rewards = torch.as_tensor(self.curr_rewards[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = self._stack(ids[:, 1:])
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        return obses, actions, curr_rewards, rewards, next_obses, not_dones


class FrameStack(gym.Wrapper):
    def __init__(self, env, k):
        gym.Wrapper.__init__(self, env)
        self._k = k
        self._frames = deque([], maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=((shp[0] * k,) + shp[1:]),
            dtype=env.observation_space.dtype
        )
        self._max_episode_steps = env._max_episode_steps

    def reset(self):
        obs = self.env.reset()
        for _ in range(self._k):
            self._frames.append(obs)
        return self._get_obs()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._frames.append(obs)
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        assert len(self._frames) == self._k
        return np.concatenate(list(self._frames), axis=0)
