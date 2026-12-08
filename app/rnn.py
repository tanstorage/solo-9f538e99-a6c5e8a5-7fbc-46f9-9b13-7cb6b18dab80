"""固定权重的循环神经网络（NumPy 实现）。

权重由固定随机种子生成，进程内/进程间均可复现，
用于振动监测序列的逐帧判分：h_t = tanh(Wxh x_t + Whh h_{t-1} + b)，
score_t = sigmoid(wy . h_t + by)。分数超过门限即记告警。
"""
from __future__ import annotations

import numpy as np


class FixedRNN:
    """权重固定的单步 RNN，float64 计算。"""

    def __init__(self, in_dim: int = 4, hidden: int = 10, seed: int = 20261208):
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        rng = np.random.default_rng(seed)
        self.Wxh = rng.normal(0.0, 0.7, size=(self.hidden, self.in_dim))
        self.Whh = rng.normal(0.0, 0.45, size=(self.hidden, self.hidden))
        self.bh = rng.normal(0.0, 0.1, size=self.hidden)
        self.wy = rng.normal(0.0, 0.9, size=self.hidden)
        self.by = 0.0

    def zero_state(self) -> np.ndarray:
        return np.zeros(self.hidden, dtype=np.float64)

    def step(self, h_prev: np.ndarray, x: np.ndarray):
        """单步推理，返回 (h_t, score_t)。"""
        h = np.tanh(self.Wxh @ x + self.Whh @ h_prev + self.bh)
        z = float(self.wy @ h + self.by)
        score = 1.0 / (1.0 + np.exp(-z))
        return h, score

    def run(self, values):
        """从头对完整序列推理，返回 (states, scores)。用于一致性校验。"""
        h = self.zero_state()
        states, scores = [], []
        for x in values:
            h, s = self.step(h, np.asarray(x, dtype=np.float64))
            states.append(h)
            scores.append(s)
        return states, scores
