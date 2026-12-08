"""演练样例场景：确定性的振动特征序列 + 预设漏帧。

帧值是 4 维振动特征（确定生成，无随机成分），其中两段突发能量
用于触发告警；DROPS 中的帧在送批时按漏帧处理（零向量判分），
之后可通过补交接口逐帧补回实测值。
"""
from __future__ import annotations

import numpy as np

TOTAL_FRAMES = 48
BATCH_SIZE = 8

# 预设漏帧（调参后选定，保证补算提交后既有新增告警也有撤回告警）
DROPS = frozenset({19, 20, 35, 42, 43})


def true_value(i: int) -> np.ndarray:
    """第 i 帧的真实振动特征（确定性）。"""
    i = int(i)
    ch0 = 0.9 * np.sin(0.31 * i) + 0.3 * np.sin(0.07 * i)
    ch1 = 0.9 * np.cos(0.23 * i + 0.4)
    # 突发段 1：第 18~21 帧强振动
    ch2 = 2.4 if 18 <= i <= 21 else 0.3 * np.sin(0.53 * i)
    # 突发段 2：第 41~44 帧反向冲击
    ch3 = -2.1 if 41 <= i <= 44 else 0.4 * np.cos(0.13 * i + 0.7)
    return np.array([ch0, ch1, ch2, ch3], dtype=np.float64)


class Scenario:
    """样例场景：按批产出连续编号的帧，漏帧帧值置空。"""

    def __init__(self, total: int = TOTAL_FRAMES, batch_size: int = BATCH_SIZE):
        self.total = int(total)
        self.batch_size = int(batch_size)
        self.sent = 0

    def _build_batch(self, start: int, end: int) -> list[dict]:
        frames = []
        for i in range(start, end):
            dropped = i in DROPS
            frames.append(
                {
                    "index": i,
                    "dropped": dropped,
                    "values": None if dropped else true_value(i).tolist(),
                }
            )
        return frames

    def peek_next_batch(self) -> list[dict]:
        """生成下一批帧但**不推进** ``sent``（批量事务认领用）。

        配合引擎的原子发布：整批成功发布后由服务层把 ``sent`` 推进到
        ``sent + len(frames)``；失败则进度保持不变，可整批重送。
        返回空列表表示样例已全部送完。
        """
        if self.sent >= self.total:
            return []
        end = min(self.sent + self.batch_size, self.total)
        return self._build_batch(self.sent, end)

    def next_batch(self) -> list[dict]:
        """产出下一批帧并推进 ``sent``；返回空列表表示样例已全部送完。"""
        frames = self.peek_next_batch()
        if frames:
            self.sent += len(frames)
        return frames

    @property
    def exhausted(self) -> bool:
        return self.sent >= self.total

    @staticmethod
    def truth(i: int) -> list[float]:
        return true_value(i).tolist()
