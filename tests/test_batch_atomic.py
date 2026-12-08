"""批量收帧修复的回归测试：

- 坏尾帧整批失败、不发布、不占帧号，修好后整批重送且分数与顺序送入一致；
- 多线程并发批事务：回执帧号连续、互不重叠，最终状态等于依次送入；
- 暂停闸门在发布前挂起时 status 仍读旧发布，恢复后原子发布；
- HTTP 层（Flask test client 与真实 threaded 服务器）端到端行为。
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from app.engine import Engine
from app.scenario import DROPS, TOTAL_FRAMES, Scenario, true_value


# ------------------------------------------------------------ 辅助
def sample_frames(start: int, end: int) -> list[dict]:
    """按样例漏帧规则构造 [start, end) 的送帧载荷。"""
    return [
        {
            "index": i,
            "dropped": i in DROPS,
            "values": None if i in DROPS else true_value(i).tolist(),
        }
        for i in range(start, end)
    ]


def sequential_engine() -> Engine:
    """按样例六批依次送入的参照引擎（固定权重，可复现）。"""
    eng = Engine()
    sc = Scenario()
    while True:
        batch = sc.next_batch()
        if not batch:
            break
        eng.ingest_batch(batch)
    return eng


def http_json(method: str, url: str, body=None, timeout: float = 15.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"ok": False, "error": raw}


def wait_gate(base: str, *, paused: bool, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    gate = {}
    while time.time() < deadline:
        _, data = http_json("GET", f"{base}/api/debug/batch")
        gate = data.get("gate", {})
        if gate.get("paused") == paused:
            return gate
        time.sleep(0.02)
    raise AssertionError(f"gate did not reach paused={paused}: {gate}")


# ------------------------------------------------------------ 引擎原子性
@pytest.mark.parametrize(
    "bad_frames,expected",
    [
        ([{"values": [1.0, 2.0, 3.0]}], "维度"),                    # 维度错误
        ([{"values": ["a", "b", "c", "d"]}], "数值向量"),            # 非数值
        ([{"values": [1.0, float("nan"), 3.0, 4.0]}], "NaN"),        # NaN
        ([{"values": [1.0, float("inf"), 3.0, 4.0]}], "Inf"),        # Inf
        ([{"not_values": True}], "values"),                          # 缺 values
        (["not-a-frame"], "帧必须是对象"),                            # 帧不是对象
        ([], "为空"),                                                 # 空批
    ],
)
def test_bad_frame_variants_publish_nothing(bad_frames, expected):
    eng = Engine()
    eng.ingest_batch(sample_frames(0, 8))  # 已发布第一批 0..7
    before = eng.status()
    with pytest.raises(ValueError, match=expected):
        eng.ingest_batch(bad_frames)
    after = eng.status()
    assert after["frame_count"] == before["frame_count"] == 8
    assert [f["score"] for f in after["frames"]] == [f["score"] for f in before["frames"]]
    assert [f["alert"] for f in after["frames"]] == [f["alert"] for f in before["frames"]]
    assert after["batches"] == before["batches"]  # 无新批次记录


def test_bad_tail_batch_then_resend_whole_batch_matches_sequential():
    ref = sequential_engine()
    eng = Engine()  # 空引擎，坏批将占用的是第 0 批的位置

    # 一批 8 帧，末尾坏帧（前 7 帧有效，尾帧维度错误）。
    bad = sample_frames(0, 7) + [{"values": [0.1, 0.2]}]
    with pytest.raises(ValueError):
        eng.ingest_batch(bad)
    assert eng.status()["frame_count"] == 0  # 失败批不占帧号

    # 修好坏帧（尾帧取样例第 7 帧真值），整批重送。
    receipts = eng.ingest_batch(sample_frames(0, 8))
    assert [r["index"] for r in receipts] == list(range(8))
    st = eng.status()
    assert st["frame_count"] == 8
    for i in range(8):
        assert st["frames"][i]["score"] == pytest.approx(ref.scores[i], abs=1e-12)
        assert st["frames"][i]["alert"] == ref.alert_flags[i]
    assert st["batches"][-1]["indices"] == list(range(8))


def test_concurrent_explicit_batches_allocate_disjoint_contiguous_indices():
    """纯引擎层：两批显式帧并发，帧号按发布顺序连续分配、互不重叠。"""
    eng = Engine()
    barrier = threading.Barrier(2)
    outcomes: dict[str, list] = {}
    errors: list[BaseException] = []

    def worker(name: str, frames: list[dict]):
        barrier.wait()
        try:
            outcomes[name] = [r["index"] for r in eng.ingest_batch(frames)]
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("A", sample_frames(0, 5)))
    t2 = threading.Thread(target=worker, args=("B", sample_frames(5, 11)))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert not errors, errors
    a, b = sorted(outcomes["A"]), sorted(outcomes["B"])
    assert len(a) == 5 and len(b) == 6
    assert a == list(range(a[0], a[0] + 5))
    assert b == list(range(b[0], b[0] + 6))
    assert not set(a) & set(b)
    assert sorted(a + b) == list(range(11))
    # 回执帧号与已发布帧序列一一对应。
    assert [f["index"] for f in eng.status()["frames"]] == list(range(11))


def test_concurrent_scenario_transaction_matches_sequential():
    """镜像服务端事务（锁内 peek 样例批次 → 原子发布 → 推进 sent）。

    两页同时点“送入一批”在该事务下串行认领样例批次，因此拿到锁的
    线程同时获得正确的样例内容与帧号，最终结果与依次送入逐位一致。
    """
    ref = sequential_engine()
    eng = Engine()
    sc = Scenario()
    for _ in range(4):  # 先顺序送 32 帧，样例恰好剩两批
        eng.ingest_batch(sc.next_batch())

    barrier = threading.Barrier(2)
    outcomes: dict[str, list] = {}
    errors: list[BaseException] = []

    def worker(name: str):
        barrier.wait()
        try:
            with eng.lock:  # 与 app.server.api_ingest_batch 同一事务边界
                frames = sc.peek_next_batch()
                claim_end = sc.sent + len(frames)
                receipts = eng.ingest_batch(frames)  # RLock 可重入
                sc.sent = claim_end
            outcomes[name] = [r["index"] for r in receipts]
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("page-A",))
    t2 = threading.Thread(target=worker, args=("page-B",))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert not errors, errors
    ids_a, ids_b = sorted(outcomes["page-A"]), sorted(outcomes["page-B"])
    assert set(ids_a) == set(range(32, 40)) or set(ids_a) == set(range(40, 48))
    assert ids_a == list(range(ids_a[0], ids_a[0] + 8))
    assert ids_b == list(range(ids_b[0], ids_b[0] + 8))
    assert not set(ids_a) & set(ids_b)
    assert sorted(ids_a + ids_b) == list(range(32, 48))
    assert sc.sent == TOTAL_FRAMES

    st = eng.status()
    assert st["frame_count"] == TOTAL_FRAMES
    assert [f["index"] for f in st["frames"]] == list(range(TOTAL_FRAMES))
    assert st["alerts"] == ref.status()["alerts"]
    assert st["missing"] == sorted(DROPS)
    for i, f in enumerate(st["frames"]):
        assert f["score"] == pytest.approx(ref.scores[i], abs=1e-12)
        assert f["alert"] == ref.alert_flags[i]


def test_gate_pause_keeps_last_published_visible_then_publishes():
    eng = Engine()
    sc = Scenario()
    eng.ingest_batch(sc.next_batch())  # 0..7 已发布
    assert eng.status()["frame_count"] == 8

    eng.batch_gate.arm()
    result: dict = {}

    def worker():
        result["receipts"] = eng.ingest_batch(sc.peek_next_batch())  # 8..15 影子批

    t = threading.Thread(target=worker)
    t.start()
    deadline = time.time() + 10
    while time.time() < deadline and not eng.batch_gate.state()["paused"]:
        time.sleep(0.01)
    gate = eng.batch_gate.state()
    assert gate["paused"] is True
    assert gate["batch"]["indices"] == list(range(8, 16))

    # 挂起期间状态仍是最近一次完整发布。
    st = eng.status()
    assert st["frame_count"] == 8
    assert [f["index"] for f in st["frames"]] == list(range(8))
    assert st["gate"]["paused"] is True

    eng.batch_gate.resume()
    t.join(timeout=10)
    assert not t.is_alive()
    assert [r["index"] for r in result["receipts"]] == list(range(8, 16))
    st = eng.status()
    assert st["frame_count"] == 16
    assert st["gate"]["paused"] is False
    assert st["batches"][-1]["base"] == 8 and st["batches"][-1]["count"] == 8


def test_reset_disarms_gate():
    eng = Engine()
    eng.batch_gate.arm()
    assert eng.batch_gate.state()["armed"] is True
    eng.reset()
    g = eng.batch_gate.state()
    assert g["armed"] is False and g["paused"] is False


# ------------------------------------------------------------ Flask 客户端
@pytest.fixture()
def client():
    from app.server import app
    import app.server as srv

    srv.engine.reset()
    srv.scenario = None
    app.config.update(TESTING=True)
    with app.test_client() as c:
        yield c
    srv.engine.reset()
    srv.scenario = None


def test_http_bad_tail_returns_400_and_keeps_last_publish(client):
    assert client.post("/api/load_sample", json={}).get_json()["ok"]
    bad = [{"values": true_value(i).tolist()} for i in range(7)]
    bad.append({"values": [1.0, 2.0]})  # 末尾坏帧
    resp = client.post("/api/ingest_batch", json={"frames": bad})
    assert resp.status_code == 400
    body = resp.get_json()
    assert body["ok"] is False and "维度" in body["error"]
    assert body["frame_count"] == 0          # 错误响应携带的是旧发布视图
    assert body["batches"] == []

    # 修好尾帧整批重送。
    good = [{"values": true_value(i).tolist()} for i in range(8)]
    resp = client.post("/api/ingest_batch", json={"frames": good})
    assert resp.status_code == 200
    body = resp.get_json()
    assert [r["index"] for r in body["ingested"]] == list(range(8))
    assert body["frame_count"] == 8


def test_http_concurrent_scenario_batches_via_threaded_live_server():
    """真实 threaded WSGI 服务器上的两页并发 + 暂停可见性（端到端）。"""
    from werkzeug.serving import make_server

    from app.server import app
    import app.server as srv

    srv.engine.reset()
    srv.scenario = None
    server = make_server("127.0.0.1", 0, app, threaded=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                code, _ = http_json("GET", f"{base}/api/status")
                if code == 200:
                    break
            except OSError:
                time.sleep(0.05)

        code, data = http_json("POST", f"{base}/api/load_sample", {})
        assert code == 200 and data["ok"]

        # 顺序参照：另起一次完整六批。
        http_json("POST", f"{base}/api/load_sample", {})
        ref_scores, ref_alerts = None, None
        for _ in range(6):
            code, data = http_json("POST", f"{base}/api/ingest_batch", {})
            assert code == 200, data
        _, st = http_json("GET", f"{base}/api/status")
        ref_scores = [f["score"] for f in st["frames"]]
        ref_alerts = st["alerts"]

        # 回到“剩两批”状态：载入并送前 4 批。
        http_json("POST", f"{base}/api/load_sample", {})
        for k in range(4):
            code, data = http_json("POST", f"{base}/api/ingest_batch", {})
            assert code == 200 and [r["index"] for r in data["ingested"]] == list(range(8 * k, 8 * k + 8))

        barrier = threading.Barrier(2)
        outcomes: dict[str, dict] = {}

        def page(name: str):
            barrier.wait()
            code, payload = http_json("POST", f"{base}/api/ingest_batch", {}, timeout=30)
            outcomes[name] = {"code": code, "ids": [r["index"] for r in payload.get("ingested", [])]}

        threads = [threading.Thread(target=page, args=("A",)), threading.Thread(target=page, args=("B",))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert all(not t.is_alive() for t in threads)
        assert outcomes["A"]["code"] == 200 and outcomes["B"]["code"] == 200
        assert sorted(outcomes["A"]["ids"] + outcomes["B"]["ids"]) == list(range(32, 48))
        assert not (set(outcomes["A"]["ids"]) & set(outcomes["B"]["ids"]))

        _, st = http_json("GET", f"{base}/api/status")
        assert st["frame_count"] == 48
        assert st["scenario"]["sent"] == 48
        assert st["alerts"] == ref_alerts
        assert [f["score"] for f in st["frames"]] == pytest.approx(ref_scores, abs=1e-12)

        # 暂停可见性：重新载入，布防，后台送第一批。
        http_json("POST", f"{base}/api/load_sample", {})
        code, data = http_json("POST", f"{base}/api/debug/batch/pause", {})
        assert code == 200 and data["gate"]["armed"] is True

        bg: dict = {}

        def send():
            bg["code"], bg["data"] = http_json("POST", f"{base}/api/ingest_batch", {}, timeout=30)

        t = threading.Thread(target=send)
        t.start()
        gate = wait_gate(base, paused=True)
        assert gate["batch"]["indices"] == list(range(8))

        code, st = http_json("GET", f"{base}/api/status")
        assert code == 200
        assert st["frame_count"] == 0 and st["scenario"]["sent"] == 0
        assert st["alerts"] == []

        code, _ = http_json("POST", f"{base}/api/debug/batch/resume", {})
        assert code == 200
        t.join(15)
        assert not t.is_alive() and bg["code"] == 200
        assert [r["index"] for r in bg["data"]["ingested"]] == list(range(8))
        _, st = http_json("GET", f"{base}/api/status")
        assert st["frame_count"] == 8 and st["scenario"]["sent"] == 8
    finally:
        server.shutdown()
        server.server_close()
        srv.engine.reset()
        srv.scenario = None
