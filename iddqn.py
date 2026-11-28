# -*- coding: utf-8 -*-
# iddqn.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
from config import Config


class QNetwork(nn.Module):
    def __init__(self):
        super(QNetwork, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(Config.STATE_DIM, Config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(Config.HIDDEN_DIM, Config.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Linear(Config.HIDDEN_DIM // 2, 1)
        )

    def forward(self, x):
        return self.fc(x)


class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0: self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree): return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def add(self, p, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1
        return (idx, self.tree[idx], self.data[dataIdx])


class PERBuffer:
    def __init__(self):
        self.tree = SumTree(Config.REPLAY_SIZE)
        self.alpha, self.beta, self.eps = Config.PER_ALPHA, Config.PER_BETA, 1e-5

    def add(self, state, action, reward, next_state, done):
        max_p = np.max(self.tree.tree[-self.tree.capacity:])
        if max_p == 0: max_p = 1.0
        self.tree.add(max_p, (state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch, idxs, priorities = [], [], []
        segment = self.tree.tree[0] / batch_size
        for i in range(batch_size):
            a, b = segment * i, segment * (i + 1)
            s = np.random.uniform(a, b)
            idx, p, data = self.tree.get(s)
            idxs.append(idx)
            priorities.append(p)
            batch.append(data)
        sampling_prob = np.array(priorities) / self.tree.tree[0]
        ISWeights = np.power(self.tree.n_entries * sampling_prob, -self.beta)
        ISWeights /= ISWeights.max()
        return batch, idxs, ISWeights

    def update_priorities(self, idxs, errors):
        for idx, error in zip(idxs, errors):
            p = (np.abs(error) + self.eps) ** self.alpha
            self.tree.update(idx, p)


class iDDQN:
    def __init__(self, wsn, chs, use_per=True):
        self.wsn = wsn
        self.chs = chs
        self.use_per = use_per
        self.eval_net = QNetwork()
        self.target_net = QNetwork()
        self.target_net.load_state_dict(self.eval_net.state_dict())
        self.optimizer = optim.Adam(self.eval_net.parameters(), lr=Config.LR)
        self.buffer = PERBuffer() if use_per else deque(maxlen=Config.REPLAY_SIZE)
        self.eps, self.step_cnt = Config.EPS_START, 0

    def _get_state(self, current, action):
        alive_ch_energies = [self.wsn.energies[c] for c in self.chs if self.wsn.alive[c]]
        mean_ch_energy = np.mean(alive_ch_energies) if len(alive_ch_energies) > 0 else 0.0
        if action == -1:
            d_ij, d_jb, e_next = self.wsn.dist_to_bs[current], 0, mean_ch_energy
        else:
            d_ij, d_jb = self.wsn.dist_matrix[current, action], self.wsn.dist_to_bs[action]
            e_next = self.wsn.energies[action]
        return np.array([
                            self.wsn.energies[current] / Config.INIT_ENERGY,
                            d_ij / Config.AREA_WIDTH,
                            d_jb / Config.AREA_WIDTH,
                            e_next / Config.INIT_ENERGY,
                            mean_ch_energy / Config.INIT_ENERGY
                        ] + [0] * (Config.STATE_DIM - 5), dtype=np.float32)

    def train(self):
        for _ in range(Config.EPISODES):
            for ch in self.chs:
                if not self.wsn.alive[ch]: continue
                curr, visited = ch, set([ch])
                for _ in range(10):
                    actions = [n for n in self.wsn.neighbor_lists[curr] if n not in visited and self.wsn.alive[n]]
                    if self.wsn.dist_to_bs[curr] <= Config.COMM_RADIUS:
                        actions.append(-1)
                    if not actions: break

                    if np.random.rand() < self.eps:
                        act = np.random.choice(actions)
                    else:
                        states = torch.FloatTensor(np.array([self._get_state(curr, a) for a in actions]))
                        with torch.no_grad():
                            act = actions[torch.argmax(self.eval_net(states)).item()]

                    # 诱导只走最短路径，制造热点，让中继节点快速消耗
                    if act == -1:
                        reward = 10.0
                    else:
                        reward = (self.wsn.dist_to_bs[curr] - self.wsn.dist_to_bs[act]) / 10.0 - 0.05

                    done = (act == -1)
                    next_state = self._get_state(act if not done else curr, -1)
                    state = self._get_state(curr, act)

                    if self.use_per:
                        self.buffer.add(state, act, reward, next_state, done)
                    else:
                        self.buffer.append((state, act, reward, next_state, done))

                    if act != -1:
                        visited.add(act)
                        curr = act
                    if done: break

            if (self.use_per and self.buffer.tree.n_entries > Config.BATCH_SIZE) or (
                    not self.use_per and len(self.buffer) > Config.BATCH_SIZE):
                if self.use_per:
                    batch, idxs, weights = self.buffer.sample(Config.BATCH_SIZE)
                else:
                    batch = [self.buffer[i] for i in
                             np.random.choice(len(self.buffer), Config.BATCH_SIZE, replace=False)]
                    weights = np.ones(Config.BATCH_SIZE)

                s, a, r, s_next, d = zip(*batch)
                s, s_next = torch.FloatTensor(np.array(s)), torch.FloatTensor(np.array(s_next))
                r, d = torch.FloatTensor(r).unsqueeze(1), torch.FloatTensor(d).unsqueeze(1)

                q_eval = self.eval_net(s)
                q_next_eval, q_next_target = self.eval_net(s_next), self.target_net(s_next)
                max_a = torch.argmax(q_next_eval, dim=1, keepdim=True)
                target = r + Config.GAMMA_DQN * (1 - d) * q_next_target.gather(1, max_a)
                loss = (torch.FloatTensor(weights).unsqueeze(1) * (q_eval - target.detach()) ** 2).mean()

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                if self.use_per: self.buffer.update_priorities(idxs,
                                                               torch.abs(q_eval - target).detach().numpy().flatten())

            self.step_cnt += 1
            if self.step_cnt % Config.TARGET_UPDATE == 0:
                self.target_net.load_state_dict(self.eval_net.state_dict())
            self.eps = max(Config.EPS_END, self.eps * 0.95)

    def get_route(self, start_ch):
        curr, path, visited = start_ch, [start_ch], set([start_ch])
        for _ in range(10):
            actions = [n for n in self.wsn.neighbor_lists[curr] if n not in visited and self.wsn.alive[n]]
            if self.wsn.dist_to_bs[curr] <= Config.COMM_RADIUS: actions.append(-1)
            if not actions: break

            states = torch.FloatTensor(np.array([self._get_state(curr, a) for a in actions]))
            with torch.no_grad():
                act = actions[torch.argmax(self.eval_net(states)).item()]

            path.append(act)
            if act == -1: break
            visited.add(act)
            curr = act
        if path[-1] != -1: path.append(-1)
        return path