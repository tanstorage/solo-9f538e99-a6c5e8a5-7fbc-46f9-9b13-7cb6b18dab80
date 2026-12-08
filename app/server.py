"""Flask 演练服务：振动监测漏帧补算演练页。

单进程演练用：全局一个 Engine 实例 + 一个样例场景。
"""
from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from .engine import Engine
from .scenario import Scenario

app = Flask(__name__)

engine = Engine()
scenario: Scenario | None = None


def ok(payload=None, **kw):
    body = {"ok": True}
    if payload:
        body.update(payload)
    body.update(kw)
    return jsonify(body)


def fail(message, status=400):
    return jsonify({"ok": False, "error": str(message)}), status


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    return ok(engine.status(), scenario=_scenario_info())


@app.post("/api/reset")
def api_reset():
    global scenario
    data = request.get_json(silent=True) or {}
    if "threshold" in data:
        engine.threshold = float(data["threshold"])
    if "max_step" in data:
        engine.max_step = max(1, int(data["max_step"]))
    engine.reset()
    scenario = None
    return ok(engine.status())


@app.post("/api/load_sample")
def api_load_sample():
    """载入样例：重置引擎并准备确定性样例场景。"""
    global scenario
    data = request.get_json(silent=True) or {}
    if "threshold" in data:
        engine.threshold = float(data["threshold"])
    if "max_step" in data:
        engine.max_step = max(1, int(data["max_step"]))
    engine.reset()
    scenario = Scenario()
    return ok(engine.status(), scenario=_scenario_info())


@app.post("/api/ingest_batch")
def api_ingest_batch():
    """送入下一批连续编号的帧。

    无请求体时从样例场景取下一批；也可显式传 {"frames": [...]}。
    """
    data = request.get_json(silent=True) or {}
    frames = data.get("frames")
    if frames is None:
        if scenario is None:
            return fail("尚未载入样例，且未提供 frames")
        frames = scenario.next_batch()
        if not frames:
            return fail("样例帧已全部送完")
    try:
        ingested = engine.ingest_batch(frames)
    except (ValueError, KeyError, TypeError) as e:
        return fail(e)
    return ok(ingested=ingested, **engine.status(), scenario=_scenario_info())


@app.post("/api/backfill")
def api_backfill():
    """补交一帧实测值（一次只补一帧）。"""
    data = request.get_json(silent=True) or {}
    try:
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
    engine.fail_next = True
    return ok(fail_next=engine.fail_next)


@app.post("/api/step")
def api_step():
    """推进一步补算。"""
    result = engine.step()
    if not result.get("ok"):
        return jsonify({**result, **engine.status()}), 500
    return ok(result, **engine.status())


@app.get("/api/verify")
def api_verify():
    """一致性校验：与更正后序列从头推理比对。"""
    return ok(engine.verify())


def _scenario_info():
    if scenario is None:
        return None
    return {"sent": scenario.sent, "total": scenario.total, "exhausted": scenario.exhausted}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
