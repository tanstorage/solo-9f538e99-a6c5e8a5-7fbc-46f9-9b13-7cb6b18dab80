"""Flask 演练服务：振动监测漏帧补算演练页。

单进程演练用：全局一个 Engine 实例 + 一个样例场景。

批量收帧的并发与原子性由两层保证：
- ``Engine.ingest_batch`` 自身是整批校验 + 影子判分 + 一次性发布的事务；
- 本模块在 ``engine.lock``（可重入）内完成"样例批次认领（peek）→
  整批判分发布 → 样例进度推进"，因此两个页面同时点"送入一批"时，
  两批被串行认领与发布，回执帧号连续且互不重叠，样例进度随批更新。

服务以 ``threaded=True`` 启动：一个送批请求在演练闸门处暂停时，
另一个页面的 ``/api/status`` 刷新仍能立即读到最近一次完整发布。
"""
from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from .engine import Engine
from .scenario import Scenario

app = Flask(__name__)

engine = Engine()
scenario: Scenario | None = None

# 本地启动方式：``BATCH_GATE=arm python -m app.server``（或 Compose 传入
# BATCH_GATE=arm）时，每次重置/载入样例后自动布防，使该样例的下一批
# 送批在发布前挂起一次，再用 /api/debug/batch/resume 或页面按钮恢复。
GATE_AUTO_ARM = os.environ.get("BATCH_GATE", "").strip().lower() in (
    "1",
    "arm",
    "pause",
    "paused",
    "true",
    "on",
)


def _maybe_auto_arm_gate() -> None:
    if GATE_AUTO_ARM:
        engine.batch_gate.arm()


_maybe_auto_arm_gate()


def ok(payload=None, **kw):
    body = {"ok": True}
    if payload:
        body.update(payload)
    body.update(kw)
    return jsonify(body)


def fail(message, status=400):
    return jsonify({"ok": False, "error": str(message)}), status


def _status_payload():
    return engine.status(), _scenario_info()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    # 刻意不持有 engine.lock：批事务在演练闸门挂起时，刷新仍须读到
    # 最近一次完整发布的帧列表/分数/告警与对应样例进度。
    st, sc_info = _status_payload()
    return ok(st, scenario=sc_info)


@app.post("/api/reset")
def api_reset():
    global scenario
    data = request.get_json(silent=True) or {}
    with engine.lock:
        if "threshold" in data:
            engine.threshold = float(data["threshold"])
        if "max_step" in data:
            engine.max_step = max(1, int(data["max_step"]))
        engine.reset()
        scenario = None
        _maybe_auto_arm_gate()
        return ok(engine.status())


@app.post("/api/load_sample")
def api_load_sample():
    """载入样例：重置引擎并准备确定性样例场景。"""
    global scenario
    data = request.get_json(silent=True) or {}
    with engine.lock:
        if "threshold" in data:
            engine.threshold = float(data["threshold"])
        if "max_step" in data:
            engine.max_step = max(1, int(data["max_step"]))
        engine.reset()
        scenario = Scenario()
        _maybe_auto_arm_gate()
        return ok(engine.status(), scenario=_scenario_info())


@app.post("/api/ingest_batch")
def api_ingest_batch():
    """送入下一批连续编号的帧（整批原子、并发串行）。

    无请求体时从样例场景认领下一批（peek，不提前推进进度）；
    也可显式传 ``{"frames": [...]}``。整批判分成功才一起发布帧列表、
    隐状态缓存、分数与告警，并推进样例进度；坏帧导致整批失败时
    不占帧号、不推进样例进度，修好后可整批重送。
    """
    data = request.get_json(silent=True) or {}
    frames = data.get("frames")

    with engine.lock:
        claim_end: int | None = None
        if frames is None:
            if scenario is None:
                return fail("尚未载入样例，且未提供 frames")
            # 只认领、不推进；进度在整批发布成功后才提交。
            frames = scenario.peek_next_batch()
            if not frames:
                return fail("样例帧已全部送完")
            claim_end = scenario.sent + len(frames)

        try:
            ingested = engine.ingest_batch(frames)
        except (ValueError, KeyError, TypeError) as e:
            # 失败批次：engine 未发布任何帧，scenario.sent 也未推进，
            # 响应携带最近一次完整状态，便于页面刷新/重渲染。
            st, sc_info = _status_payload()
            return jsonify({"ok": False, "error": str(e), **st, "scenario": sc_info}), 400

        if claim_end is not None:
            # 与帧发布处于同一临界区、同一批结果：样例进度随该批更新。
            scenario.sent = claim_end

        st, sc_info = _status_payload()
        return ok(
            ingested=ingested,
            batch={
                "base": ingested[0]["index"],
                "count": len(ingested),
                "indices": [r["index"] for r in ingested],
            },
            **st,
            scenario=sc_info,
        )


@app.post("/api/backfill")
def api_backfill():
    """补交一帧实测值（一次只补一帧）。"""
    data = request.get_json(silent=True) or {}
    try:
        with engine.lock:
            result = engine.backfill(data["index"], data["values"])
    except (ValueError, KeyError, TypeError) as e:
        return fail(e)
    return ok(result, **engine.status())


@app.get("/api/truth/<int:index>")
def api_truth(index: int):
    """取样例中某帧的真实实测值（用于补交表单自动填充）。"""
    if scenario is None:
        return fail("尚未载入样例")
    if not 0 <= index < scenario.total:
        return fail("帧序号超出样例范围")
    return ok(index=index, values=Scenario.truth(index))


@app.post("/api/config")
def api_config():
    """设置每步最多补算帧数 / 门限。"""
    data = request.get_json(silent=True) or {}
    try:
        with engine.lock:
            if "max_step" in data:
                engine.max_step = max(1, int(data["max_step"]))
            if "threshold" in data:
                engine.threshold = float(data["threshold"])
                # 门限变化只影响后续判定口径，这里同步重标已提交告警标志
                engine.alert_flags = [s > engine.threshold for s in engine.scores]
    except (ValueError, TypeError) as e:
        return fail(e)
    return ok(engine.status())


@app.post("/api/fail_next")
def api_fail_next():
    """注入：下一步补算失败（保留旧结果，可重试）。"""
    with engine.lock:
        engine.fail_next = True
    return ok(fail_next=engine.fail_next)


@app.post("/api/step")
def api_step():
    """推进一步补算。"""
    with engine.lock:
        result = engine.step()
    if not result.get("ok"):
        return jsonify({**result, **engine.status()}), 500
    return ok(result, **engine.status())


@app.get("/api/verify")
def api_verify():
    """一致性校验：与更正后序列从头推理比对。"""
    return ok(engine.verify())


# ------------------------------------------------- 本地演练：批暂停/恢复
@app.get("/api/debug/batch")
def api_batch_gate_status():
    """查看批量收帧闸门状态（是否布防/是否有批挂起及挂起帧号区间）。"""
    return ok(gate=engine.batch_gate.state())


@app.post("/api/debug/batch/pause")
def api_batch_pause():
    """布防：下一次 ``/api/ingest_batch`` 在整批判分后、发布前挂起一次。"""
    gate = engine.batch_gate.arm()
    return ok(
        gate=gate,
        message="已布防：下一批送帧将在判分完成、原子发布前暂停；"
        "可用 POST /api/debug/batch/resume 恢复，或在页面点“恢复送批”。",
    )


@app.post("/api/debug/batch/resume")
def api_batch_resume():
    """恢复当前挂起的送批判分（若无挂起则解除布防）。"""
    gate = engine.batch_gate.resume()
    return ok(gate=gate, message="已恢复挂起的送批判分，该批将原子发布。")


def _scenario_info():
    if scenario is None:
        return None
    return {"sent": scenario.sent, "total": scenario.total, "exhausted": scenario.exhausted}


if __name__ == "__main__":
    # threaded=True：允许一个送批请求在闸门处暂停时，其它页面的状态刷新
    # 等请求并发处理（否则单线程开发服务器会被挂起请求阻塞）。
    app.run(host="0.0.0.0", port=8000, threaded=True)
