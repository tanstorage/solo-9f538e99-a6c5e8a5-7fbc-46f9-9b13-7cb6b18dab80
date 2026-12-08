"""监测引擎：批量原子收帧、漏帧零向量判分、实测值补交、限步补算与原子提交。

核心规则：
- 帧按连续编号分批到达；漏帧以零向量即时判分，告警立即可见。
- **批量收帧为事务**：整批先校验并在影子序列上判分，全部成功后才在同一
  临界区一次性发布帧列表、隐状态缓存、分数与告警；任一端坏帧都不写入
  已发布视图，失败批次不占用帧号，修好后可整批重送。
- 批事务由 ``self.lock`` 串行化：多页面/多线程同时送批时，各批回执帧号
  连续、互不重叠，最终帧序/分数/告警与依次送入完全一致。
- 发布前经过 ``batch_gate`` 检查点，供本地演练暂停/恢复一次送批判分；
  挂起期间 ``status()`` 仍读取最近一次完整发布的结果。
- 实测值一次只补交一帧，先记入待生效区（pending），不立即改分。
- 补算按"每步最多 K 帧"推进；补算期间新帧仍按旧（已提交）序列判分。
- 补算游标追齐所有已接收帧时才一次性提交：更新分数与告警，
  并给出新增/撤回告警清单；提交结果与更正后序列从头推理一致。
- 可注入一步失败：失败时保留旧结果，可安全重试。
"""
from __future__ import annotations

import threading

import numpy as np

from .rnn import FixedRNN

FLOAT_BYTES = 8  # float64


class BatchPauseGate:
    """本地演练闸门：把"下一批"挂在影子判分完成、原子发布之前。

    用法：
    - ``arm()`` 布防一次性暂停；
    - 批事务在发布前调用 ``checkpoint(info)``，若已布防则阻塞直到
      ``resume()``；
    - 挂起期间引擎已发布状态保持不变，``/api/status`` 可正常刷新。
    """

    def __init__(self):
        self._cond = threading.Condition()
        self.armed = False        # 下一个检查点是否挂起（一次性）
        self.paused = False       # 当前是否有批次正挂起
        self.info: dict | None = None
        self.pause_count = 0
        self.resume_count = 0

    def arm(self) -> dict:
        """布防：下一批送帧在发布前挂起。"""
        with self._cond:
            self.armed = True
            self._cond.notify_all()
            return self.state()

    def resume(self) -> dict:
        """恢复挂起的批次（同时解除布防）。"""
        with self._cond:
            self.armed = False
            if self.paused:
                self.paused = False
                self.info = None
                self.resume_count += 1
            self._cond.notify_all()
            return self.state()

    def checkpoint(self, info: dict) -> None:
        """批事务发布前检查点；未布防时立即返回。"""
        with self._cond:
            if not self.armed:
                return
            self.armed = False  # 一次性布防
            self.paused = True
            self.info = dict(info)
            self.pause_count += 1
            self._cond.notify_all()
            while self.paused:
                self._cond.wait(timeout=0.1)

    def state(self) -> dict:
        with self._cond:
            return {
                "armed": self.armed,
                "paused": self.paused,
                "batch": None if self.info is None else dict(self.info),
                "pause_count": self.pause_count,
                "resume_count": self.resume_count,
            }

    def reset(self) -> None:
        with self._cond:
            self.armed = False
            self.paused = False
            self.info = None
            self.pause_count = 0
            self.resume_count = 0
            self._cond.notify_all()


class Engine:
    def __init__(self, rnn: FixedRNN | None = None, threshold: float = 0.75, max_step: int = 4):
        self.rnn = rnn or FixedRNN()
        self.threshold = float(threshold)
        self.max_step = max(1, int(max_step))
        # 事务锁：串行化批量收帧（含样例认领）等状态变更；可重入，
        # 服务层持锁调用 engine.ingest_batch 不会自死锁。
        self.lock = threading.RLock()
        # 视图锁：仅保护已发布序列的快照读取与一次性发布写入，
        # 不跨越闸门等待，因此批暂停时 /api/status 仍可立即返回。
        self._view_lock = threading.Lock()
        self.batch_gate = BatchPauseGate()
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
        self.commits: list[dict] = []        # 历次补算提交记录
        self.batch_commits: list[dict] = []  # 历次批量收帧的原子发布记录
        self.batch_seq = 0
        self.batch_gate.reset()

    # ------------------------------------------------------------------ 接收
    @staticmethod
    def _prepare_frame(fr: dict, in_dim: int) -> tuple[bool, np.ndarray]:
        """校验并归一化单帧；坏帧抛 ValueError，且不产生任何状态副作用。"""
        if not isinstance(fr, dict):
            raise ValueError("帧必须是对象，如 {\"values\": [...]} 或 {\"dropped\": true}")
        dropped = bool(fr.get("dropped"))
        if dropped:
            return True, np.zeros(in_dim, dtype=np.float64)
        if "values" not in fr or fr["values"] is None:
            raise ValueError("坏帧：非漏帧缺少 values（若为漏帧请标记 dropped=true）")
        try:
            x = np.asarray(fr["values"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"坏帧：values 无法转为数值向量（{exc}）") from exc
        if x.shape != (in_dim,):
            raise ValueError(f"坏帧：帧维度应为 {in_dim}，实际形状为 {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("坏帧：values 含 NaN 或 Inf")
        return False, x

    def ingest_batch(self, frames: list[dict]) -> list[dict]:
        """送入一批连续编号的帧（原子事务）。漏帧 dropped=True，以零向量判分。

        返回每帧回执 ``{index, dropped, score, alert}``；帧号在发布时按当前
        已发布帧数连续分配。整批任一帧失败都会抛出 ValueError 且不发布任何
        帧，因此失败批次不占帧号。并发调用由 ``self.lock`` 串行化。

        补算进行中也可调用：新帧始终按已提交（旧）序列的尾隐状态判分，
        并自动纳入本次补算的追齐范围。
        """
        if not isinstance(frames, (list, tuple)):
            raise ValueError("frames 必须是帧列表")
        if len(frames) == 0:
            raise ValueError("批次为空：每批至少需要 1 帧")

        with self.lock:
            # 1) 整批校验：任何坏帧在此处抛出，已发布状态完全不变。
            prepared = [self._prepare_frame(fr, self.rnn.in_dim) for fr in frames]
            threshold = self.threshold

            # 2) 影子判分：从已提交尾隐状态续算整批，结果先放局部变量。
            base = len(self.values)
            new_values: list[np.ndarray] = []
            new_missing: list[bool] = []
            new_states: list[np.ndarray] = []
            new_scores: list[float] = []
            new_alerts: list[bool] = []
            receipts: list[dict] = []
            h_prev = self.states[-1] if self.states else self.rnn.zero_state()
            for j, (dropped, x) in enumerate(prepared):
                h, s = self.rnn.step(h_prev, x)
                h_prev = h
                idx = base + j
                alert = bool(s > threshold)
                new_values.append(x)
                new_missing.append(dropped)
                new_states.append(h)
                new_scores.append(float(s))
                new_alerts.append(alert)
                receipts.append(
                    {
                        "index": idx,
                        "dropped": dropped,
                        "score": float(s),
                        "alert": alert,
                    }
                )

            # 3) 演练闸门：影子判分完成、尚未发布；挂起期间旧结果仍可见。
            self.batch_gate.checkpoint(
                {
                    "base": base,
                    "count": len(prepared),
                    "indices": [base + j for j in range(len(prepared))],
                    "first_score": new_scores[0],
                    "last_score": new_scores[-1],
                }
            )

            # 4) 原子发布：帧列表 / 漏帧标记 / 隐状态缓存 / 分数 / 告警一起更新。
            with self._view_lock:
                self.values.extend(new_values)
                self.missing.extend(new_missing)
                self.states.extend(new_states)
                self.scores.extend(new_scores)
                self.alert_flags.extend(new_alerts)
                self.batch_seq += 1
                self.batch_commits.append(
                    {
                        "seq": self.batch_seq,
                        "base": base,
                        "count": len(prepared),
                        "indices": [r["index"] for r in receipts],
                        "dropped": [r["index"] for r in receipts if r["dropped"]],
                        "alerts": [r["index"] for r in receipts if r["alert"]],
                    }
                )
            return receipts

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
        with self.lock:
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
        with self._view_lock:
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
        """最近一次完整发布的快照；批暂停期间也可立即读取。"""
        with self._view_lock:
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
                "batches": list(self.batch_commits),
                "gate": self.batch_gate.state(),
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
