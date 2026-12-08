"""引擎与接口自测：漏帧零向量判分、逐帧补交、限步补算、失败重试、从头一致性。"""
import numpy as np
import pytest

from app.engine import Engine
from app.rnn import FixedRNN
from app.scenario import DROPS, TOTAL_FRAMES, Scenario, true_value


def make_engine(max_step=4):
    return Engine(rnn=FixedRNN(), threshold=0.75, max_step=max_step)


def feed_all(engine):
    sc = Scenario()
    while True:
        batch = sc.next_batch()
        if not batch:
            break
        engine.ingest_batch(batch)


def drain(engine, max_steps=1000):
    """逐步推进直到补算完成；返回各步结果。"""
    results = []
    for _ in range(max_steps):
        r = engine.step()
        results.append(r)
        assert r["ok"]
        if r["done"]:
            break
    return results


def corrected_values():
    """全部补交生效后的更正序列（用于独立从头推理）。"""
    return [true_value(i) for i in range(TOTAL_FRAMES)]


# ------------------------------------------------------------ 引擎核心
def test_dropped_frames_scored_with_zero_vector():
    eng = make_engine()
    feed_all(eng)
    assert eng.status()["frame_count"] == TOTAL_FRAMES
    assert eng.status()["missing"] == sorted(DROPS)
    for i in DROPS:
        assert np.allclose(eng.values[i], 0.0)  # 漏帧以零向量判分
    assert len(eng.states) == TOTAL_FRAMES  # 隐状态缓存覆盖全部帧


def test_backfill_one_frame_only_and_validation():
    eng = make_engine()
    feed_all(eng)
    idx = sorted(DROPS)[0]
    out = eng.backfill(idx, true_value(idx))
    assert out["pending"] == [idx]
    with pytest.raises(ValueError):
        eng.backfill(idx, true_value(idx))          # 重复补交
    with pytest.raises(ValueError):
        eng.backfill(0, true_value(0))              # 非漏帧
    with pytest.raises(ValueError):
        eng.backfill(TOTAL_FRAMES + 5, [0, 0, 0, 0])  # 越界
    with pytest.raises(ValueError):
        eng.backfill(sorted(DROPS)[1], [1.0, 2.0])  # 维度错误


def test_step_budget_respected():
    eng = make_engine(max_step=3)
    feed_all(eng)
    for i in sorted(DROPS):
        eng.backfill(i, true_value(i))
    r = eng.step()
    assert r["ok"] and not r["done"]
    assert r["recomputed"] == 3  # 每步最多补算 3 帧


def test_commit_matches_from_scratch_and_alert_diff():
    eng = make_engine(max_step=4)
    feed_all(eng)
    zero_alerts = set(eng.status()["alerts"])
    for i in sorted(DROPS):
        eng.backfill(i, true_value(i))
    results = drain(eng)
    commit = results[-1]["commit"]

    # 与更正后序列从头推理一致
    v = eng.verify()
    assert v["match"], v
    states, scores = eng.rnn.run(corrected_values())
    for i in range(TOTAL_FRAMES):
        assert np.allclose(states[i], eng.states[i], atol=1e-12)
        assert scores[i] == pytest.approx(eng.scores[i], abs=1e-12)

    # 新增/撤回告警清单与独立比对一致
    true_alerts = {i for i, s in enumerate(scores) if s > eng.threshold}
    assert set(commit["added"]) == true_alerts - zero_alerts
    assert set(commit["retracted"]) == zero_alerts - true_alerts
    assert commit["added"] and commit["retracted"]  # 样例应同时产生新增与撤回
    assert commit["recomputed"] == TOTAL_FRAMES - min(DROPS)  # 实际补算帧数


def test_ingest_during_recompute_extends_target():
    eng = make_engine(max_step=4)
    sc = Scenario()
    eng.ingest_batch(sc.next_batch())   # 0..7，无漏帧
    eng.ingest_batch(sc.next_batch())   # 8..15
    eng.ingest_batch(sc.next_batch())   # 16..23，含漏帧 19、20
    eng.backfill(19, true_value(19))
    eng.backfill(20, true_value(20))
    r1 = eng.step()
    assert r1["target"] == 24
    # 补算期间继续接收新帧，仍按旧序列判分
    eng.ingest_batch(sc.next_batch())   # 24..31
    eng.ingest_batch(sc.next_batch())   # 32..39，含漏帧 35
    eng.backfill(35, true_value(35))
    drain(eng)
    assert eng.status()["frame_count"] == 40
    v = eng.verify()
    assert v["match"], v
    # 提交后漏帧标记全部清除
    assert eng.status()["missing"] == []


def test_late_backfill_before_cursor_restarts_session():
    eng = make_engine(max_step=2)
    feed_all(eng)
    eng.backfill(43, true_value(43))
    eng.step()  # 游标越过 42
    assert eng.session["cursor"] > 42
    eng.backfill(42, true_value(42))  # 补交帧落在游标之前 → 会话回退
    assert eng.session["cursor"] == 42
    drain(eng)
    assert eng.verify()["match"]


def test_simulated_failure_keeps_old_results_and_retry():
    eng = make_engine(max_step=4)
    feed_all(eng)
    for i in sorted(DROPS):
        eng.backfill(i, true_value(i))
    scores_before = list(eng.scores)
    states_before = [h.copy() for h in eng.states]

    eng.fail_next = True
    r = eng.step()
    assert r["ok"] is False
    assert eng.scores == scores_before  # 旧结果保留
    assert all(np.array_equal(a, b) for a, b in zip(states_before, eng.states))
    assert eng.session is None          # 失败未开启补算
    assert eng.fail_next is False       # 注入已消耗，可重试

    drain(eng)                          # 重试成功
    assert eng.verify()["match"]


def test_cache_bytes():
    eng = make_engine()
    feed_all(eng)
    assert eng.cache_bytes() == TOTAL_FRAMES * eng.rnn.hidden * 8
    eng.backfill(19, true_value(19))
    eng.step()
    assert eng.shadow_bytes() > 0
    drain(eng)
    assert eng.shadow_bytes() == 0


# ------------------------------------------------------------ Flask 接口
@pytest.fixture()
def client():
    from app.server import app
    import app.server as srv

    srv.engine.reset()
    srv.scenario = None
    app.config.update(TESTING=True)
    with app.test_client() as c:
        yield c


def test_flask_full_drill(client):
    assert client.post("/api/load_sample", json={}).get_json()["ok"]
    # 送完全部样例帧
    for _ in range(TOTAL_FRAMES // 8):
        resp = client.post("/api/ingest_batch", json={})
        assert resp.get_json()["ok"]
    st = client.get("/api/status").get_json()
    assert st["frame_count"] == TOTAL_FRAMES
    assert st["missing"] == sorted(DROPS)

    # 逐帧补交（一次一帧），实测值取自样例真值接口
    for i in sorted(DROPS):
        truth = client.get(f"/api/truth/{i}").get_json()["values"]
        assert client.post("/api/backfill", json={"index": i, "values": truth}).get_json()["ok"]

    # 注入一步失败 → 保留旧结果 → 重试
    client.post("/api/config", json={"max_step": 5})
    client.post("/api/fail_next")
    bad = client.post("/api/step")
    assert bad.status_code == 500 and bad.get_json()["ok"] is False
    steps = 0
    while True:
        r = client.post("/api/step").get_json()
        assert r["ok"]
        steps += 1
        if r.get("done"):
            break
    assert steps > 1  # 步限生效，多步才追齐

    st = client.get("/api/status").get_json()
    assert st["commits"], "应有一次提交"
    commit = st["commits"][-1]
    assert commit["added"] and commit["retracted"]
    assert st["cache_bytes"] == TOTAL_FRAMES * st["hidden"] * 8

    v = client.get("/api/verify").get_json()
    assert v["match"]


def test_flask_backfill_rejects_non_missing(client):
    client.post("/api/load_sample", json={})
    client.post("/api/ingest_batch", json={})
    resp = client.post("/api/backfill", json={"index": 0, "values": [0, 0, 0, 0]})
    assert resp.status_code == 400
