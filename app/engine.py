"""监测引擎：漏帧零向量判分、实测值补交、限步补算与原子提交。

核心规则：
- 帧按连续编号分批到达；漏帧以零向量即时判分，告警立即可见。
- 实测值一次只补交一帧，先记入待生效区（pending），不立即改分。
- 补算按"每步最多 K 帧"推进；补算期间新帧仍按旧（已提交）序列判分。
- 补算游标追齐所有已接收帧时才一次性提交：更新分数与告警，
  并给出新增/撤回告警清单；提交结果与更正后序列从头推理一致。
- 可注入一步失败：失败时保留旧结果，可安全重试。
"""
from __future__ import annotations

import numpy as np

from .rnn import FixedRNN

FLOAT_BYTES = 8  # float64


class Engine:
    def __init__(self, rnn: FixedRNN | None = None, threshold: float = 0.75, max_step: int = 4):
        self.rnn = rnn or FixedRNN()
        self.threshold = float(threshold)
        self.max_step = max(1, int(max_step))
        self.reset()

    # ------------------------------------------------------------------ 状态
    def reset(self):
        self.values: list[np.ndarray] = []   # 已提交序列实际用于判分的帧值（漏帧为零向量）
        self.missing: list[bool] = []        # 每帧是否仍是漏帧
        self.states: list[np.ndarray] = []   # 历史隐状态缓存（已提交）
        self.scores: list[float] = []
        self.alert_flags: list[bool] = []
        self.pending: dict[int, np.ndarray] = {}  # 已补交、待生效的实测值
        self.session: dict | None = None     # 进行中的补算会话
        self.fail_next = False               # 注入：下一步失败
        self.commits: list[dict] = []        # 历次提交记录

    # ------------------------------------------------------------------ 接收
    def ingest_batch(self, frames: list[dict]) -> list[dict]:
        """送入一批连续编号的帧。漏帧 dropped=True，以零向量判分。

        补算进行中也可调用：新帧始终按已提交（旧）序列的尾隐状态判分，
        并自动纳入本次补算的追齐范围。
        """
        out = []
        for fr in frames:
            idx = len(self.values)
            dropped = bool(fr.get("dropped"))
            if dropped:
                x = np.zeros(self.rnn.in_dim, dtype=np.float64)
            else:
                x = np.asarray(fr["values"], dtype=np.float64)
                if x.shape != (self.rnn.in_dim,):
                    raise ValueError(f"帧 {idx} 维度应为 {self.rnn.in_dim}")
            h_prev = self.states[-1] if self.states else self.rnn.zero_state()
            h, s = self.rnn.step(h_prev, x)
            self.values.append(x)
            self.missing.append(dropped)
            self.states.append(h)
            self.scores.append(float(s))
            self.alert_flags.append(bool(s > self.threshold))
            out.append(
                {
                    "index": idx,
                    "dropped": dropped,
                    "score": float(s),
                    "alert": bool(s > self.threshold),
                }
            )
        return out

    # ------------------------------------------------------------------ 补交
    def backfill(self, index: int, values) -> dict:
        """补交一帧实测值（一次只补一帧）。只登记，不改分。"""
        index = int(index)
        if not 0 <= index < len(self.values):
            raise ValueError(f"帧序号 {index} 越界（已接收 {len(self.values)} 帧）")
        if not self.missing[index]:
            raise ValueError(f"帧 {index} 不是漏帧，无需补交")
        if index in self.pending:
            raise ValueError(f"帧 {index} 已有待生效的实测值")
        x = np.asarray(values, dtype=np.float64)
        if x.shape != (self.rnn.in_dim,):
            raise ValueError(f"实测值维度应为 {self.rnn.in_dim}")
        self.pending[index] = x
        # 若补交帧落在补算游标之前，游标回退到最早待生效帧重算
        if self.session is not None and index < self.session["cursor"]:
            self._open_session()
        return {"index": index, "pending": sorted(self.pending)}

    # ------------------------------------------------------------------ 补算
    def _open_session(self):
        start = min(self.pending)
        h_prev = self.states[start - 1] if start > 0 else self.rnn.zero_state()
        self.session = {
            "start": start,
            "cursor": start,
            "h": h_prev.copy(),
            "states": {},   # 影子隐状态缓存：帧号 -> h_t
            "scores": {},   # 影子分数：帧号 -> score
            "recomputed": 0,
        }

    def step(self) -> dict:
        """推进一步补算，本步最多补算 max_step 帧。"""
        if self.fail_next:
            self.fail_next = False
            return {"ok": False, "error": "模拟注入的一步失败：旧结果已保留，可重试"}
        if self.session is None:
            if not self.pending:
                return {"ok": True, "done": True, "recomputed": 0, "message": "没有待补算的帧"}
            self._open_session()
        sess = self.session
        target = len(self.values)  # 追齐目标：当前已接收的全部帧
        n = min(self.max_step, target - sess["cursor"])
        for i in range(sess["cursor"], sess["cursor"] + n):
            x = self.pending.get(i, self.values[i])
            h, s = self.rnn.step(sess["h"], x)
            sess["h"] = h
            sess["states"][i] = h
            sess["scores"][i] = float(s)
            sess["recomputed"] += 1
        sess["cursor"] += n
        result = {
            "ok": True,
            "done": False,
            "recomputed": n,
            "cursor": sess["cursor"],
            "target": target,
        }
        if sess["cursor"] >= target:
            result["commit"] = self._commit()
            result["done"] = True
        return result

    def _commit(self) -> dict:
        """追齐后原子提交：更新分数与告警，给出新增/撤回清单。"""
        sess = self.session
        start, end = sess["start"], len(self.values)
        added, retracted = [], []
        for i in range(start, end):
            new_alert = sess["scores"][i] > self.threshold
            old_alert = self.alert_flags[i]
            if new_alert and not old_alert:
                added.append(i)
            elif old_alert and not new_alert:
                retracted.append(i)
        for i in range(start, end):
            self.values[i] = self.pending.get(i, self.values[i])
            self.states[i] = sess["states"][i]
            self.scores[i] = sess["scores"][i]
            self.alert_flags[i] = sess["scores"][i] > self.threshold
        for i in self.pending:
            self.missing[i] = False
        summary = {
            "start": start,
            "end": end,
            "recomputed": sess["recomputed"],  # 本次实际补算帧数
            "added": added,
            "retracted": retracted,
            "corrected": sorted(self.pending),
        }
        self.commits.append(summary)
        self.pending.clear()
        self.session = None
        return summary

    # ------------------------------------------------------------------ 校验
    def verify(self, atol: float = 1e-10) -> dict:
        """用更正后的已提交序列从头推理，与当前状态逐帧比对。"""
        states, scores = self.rnn.run(self.values)
        max_state_diff = 0.0
        max_score_diff = 0.0
        alerts_match = True
        for i in range(len(self.values)):
            if states:
                max_state_diff = max(
                    max_state_diff, float(np.max(np.abs(states[i] - self.states[i])))
                )
            max_score_diff = max(max_score_diff, abs(scores[i] - self.scores[i]))
            if (scores[i] > self.threshold) != self.alert_flags[i]:
                alerts_match = False
        match = max_state_diff <= atol and max_score_diff <= atol and alerts_match
        return {
            "match": bool(match),
            "max_state_diff": max_state_diff,
            "max_score_diff": max_score_diff,
            "alerts_match": alerts_match,
        }

    # ------------------------------------------------------------------ 视图
    def cache_bytes(self) -> int:
        """历史隐状态缓存字节数（已提交部分）。"""
        return len(self.states) * self.rnn.hidden * FLOAT_BYTES

    def shadow_bytes(self) -> int:
        """补算会话的影子隐状态缓存字节数。"""
        if not self.session:
            return 0
        return len(self.session["states"]) * self.rnn.hidden * FLOAT_BYTES

    def status(self) -> dict:
        sess = self.session
        return {
            "threshold": self.threshold,
            "max_step": self.max_step,
            "fail_next": self.fail_next,
            "frame_count": len(self.values),
            "missing": [i for i, m in enumerate(self.missing) if m],
            "pending": sorted(self.pending),
            "alerts": [i for i, a in enumerate(self.alert_flags) if a],
            "session": None
            if sess is None
            else {
                "start": sess["start"],
                "cursor": sess["cursor"],
                "target": len(self.values),
                "recomputed": sess["recomputed"],
            },
            "cache_bytes": self.cache_bytes(),
            "shadow_bytes": self.shadow_bytes(),
            "hidden": self.rnn.hidden,
            "in_dim": self.rnn.in_dim,
            "commits": self.commits,
            "frames": [
                {
                    "index": i,
                    "missing": self.missing[i],
                    "pending": i in self.pending,
                    "score": self.scores[i],
                    "alert": self.alert_flags[i],
                }
                for i in range(len(self.values))
            ],
        }
