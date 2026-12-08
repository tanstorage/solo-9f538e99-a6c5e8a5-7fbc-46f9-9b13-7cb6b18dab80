#!/usr/bin/env python3
"""批量收帧修复的端到端试跑脚本（仅用标准库，走真实 HTTP）。

覆盖三项验收场景：
  A. 末尾坏帧整批失败：接口 400、已发布视图/帧号/样例进度均不变；
     修好坏帧后整批重送成功，回执帧号连续，分数与依次送入的参照一致。
  B. 样例至少剩两批时两页并发“送入一批”：两批都成功，回执帧号连续、
     互不重叠；最终帧序/分数/告警与逐批顺序送入完全一致。
  C. 一批判分在发布前暂停时，另一页刷新 /api/status 仍能看到最近一次
     完整发布的结果与对应样例进度；恢复后该批原子发布。

用法：
  python scripts/trial_batch.py                         # 试跑 http://127.0.0.1:8000
  python scripts/trial_batch.py --base-url http://host:8000
  python scripts/trial_batch.py --spawn                 # 脚本自行启动 app.server
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE = "http://127.0.0.1:8000"

_failures: list[str] = []
_checks = 0


def check(name: str, ok: bool, detail: str = "") -> bool:
    global _checks
    _checks += 1
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        _failures.append(f"{name}: {detail}")
    return ok


def http(method: str, path: str, body=None, timeout: float = 30.0, base: str = DEFAULT_BASE):
    url = base.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"ok": False, "error": raw}
        return exc.code, payload


def wait_ready(base: str, timeout: float = 40.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status, _ = http("GET", "/api/status", timeout=3, base=base)
            if status == 200:
                return True
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    return False


def load_sample(base: str):
    status, data = http("POST", "/api/load_sample", {}, base=base)
    assert status == 200 and data.get("ok"), f"load_sample failed: {status} {data}"
    return data


def truth(base: str, i: int) -> list[float]:
    status, data = http("GET", f"/api/truth/{i}", base=base)
    assert status == 200 and data.get("ok"), f"truth {i} failed: {status} {data}"
    return data["values"]


def snapshot(st: dict) -> dict:
    return {
        "frame_count": st["frame_count"],
        "alerts": list(st["alerts"]),
        "missing": list(st["missing"]),
        "indices": [f["index"] for f in st["frames"]],
        "scores": [f["score"] for f in st["frames"]],
        "alert_flags": [f["alert"] for f in st["frames"]],
        "scenario_sent": st["scenario"]["sent"] if st.get("scenario") else None,
    }


def start_server() -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.server"],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if not wait_ready(DEFAULT_BASE):
        out = proc.stdout.read(4000) if proc.stdout else ""
        proc.terminate()
        raise RuntimeError(f"server did not become ready;\n{out}")
    return proc


# --------------------------------------------------------------------- A
def trial_bad_frame_resend(base: str, ref: dict):
    print("\n== A. 末尾坏帧：整批失败不发布，修好后整批重送 ==")
    load_sample(base)

    # 8 帧一批：前 7 帧取样例真值 0..6（均非漏帧），末尾第 8 帧维度错误。
    bad_frames = [{"values": truth(base, i)} for i in range(7)]
    bad_frames.append({"values": [1.0, 2.0]})  # 坏尾帧：应为 4 维

    t0 = time.time()
    status, data = http("POST", "/api/ingest_batch", {"frames": bad_frames}, base=base)
    elapsed = time.time() - t0
    check("坏批返回 HTTP 400", status == 400, f"status={status}")
    check("坏批响应 ok=false 且带错误原因", data.get("ok") is False and "维度" in str(data.get("error")),
          f"data={data.get('error')!r}")

    st = http("GET", "/api/status", base=base)[1]
    check("失败批次不占帧号：frame_count=0", st["frame_count"] == 0, f"frame_count={st['frame_count']}")
    check("失败后无批次发布记录", len(st["batches"]) == 0, f"batches={st['batches']}")
    check("失败后无告警", st["alerts"] == [], f"alerts={st['alerts']}")
    check("失败后样例进度仍为 0", st["scenario"]["sent"] == 0, f"sent={st['scenario']['sent']}")
    check("状态刷新快速返回", elapsed < 5.0, f"{elapsed:.2f}s")

    # 修好坏尾帧（取真值 7），整批重送。
    good_frames = [{"values": truth(base, i)} for i in range(8)]
    status, data = http("POST", "/api/ingest_batch", {"frames": good_frames}, base=base)
    check("修好后整批重送成功", status == 200 and data.get("ok"), f"status={status} data={str(data)[:300]}")
    ids = [r["index"] for r in data.get("ingested", [])]
    check("重送回执帧号连续为 0..7", ids == list(range(8)), f"ids={ids}")
    check("响应 batch.indices 与回执一致", data.get("batch", {}).get("indices") == list(range(8)),
          f"batch={data.get('batch')}")

    st = http("GET", "/api/status", base=base)[1]
    check("重送后 frame_count=8", st["frame_count"] == 8, f"frame_count={st['frame_count']}")
    check("重送后批次记录区间 [0,8)", st["batches"][-1]["base"] == 0 and st["batches"][-1]["count"] == 8,
          f"batches={st['batches']}")
    max_diff = max(abs(f["score"] - ref["scores"][i]) for i, f in enumerate(st["frames"][:8]))
    check("重送批分数与依次送入参照逐帧一致（<1e-12）", max_diff < 1e-12, f"max_diff={max_diff}")

    # 成功批之后再来一个单帧坏批，仍不得占用下一帧号。
    status, data = http("POST", "/api/ingest_batch", {"frames": [{"values": [0.0, 0.0]}]}, base=base)
    check("成功后坏批同样被拒（400）", status == 400 and data.get("ok") is False, f"status={status}")
    status, data = http("POST", "/api/ingest_batch", {"frames": [{"values": truth(base, 8)}]}, base=base)
    check("坏批之后的好帧拿到帧号 8", status == 200 and [r["index"] for r in data["ingested"]] == [8],
          f"data={str(data)[:200]}")
    st = http("GET", "/api/status", base=base)[1]
    check("最终 frame_count=9", st["frame_count"] == 9, f"frame_count={st['frame_count']}")


# --------------------------------------------------------------------- B
def sequential_reference(base: str) -> dict:
    print("\n== 参照：样例六批依次送入 ==")
    load_sample(base)
    receipt_ranges = []
    for k in range(6):
        status, data = http("POST", "/api/ingest_batch", {}, base=base)
        assert status == 200 and data.get("ok"), f"sequential batch {k} failed: {status} {data}"
        ids = [r["index"] for r in data["ingested"]]
        receipt_ranges.append(ids)
    expected = [list(range(8 * k, 8 * k + 8)) for k in range(6)]
    assert receipt_ranges == expected, f"sequential ranges mismatch: {receipt_ranges}"
    st = http("GET", "/api/status", base=base)[1]
    ref = snapshot(st)
    print(f"  参照完成：frame_count={ref['frame_count']} alerts={ref['alerts']} missing={ref['missing']}")
    return ref


def trial_concurrent(base: str, ref: dict):
    print("\n== B. 剩两批时两页并发送入（交错送批） ==")
    load_sample(base)
    # 先依次送完前 4 批（32 帧），样例恰好还剩 2 批。
    for k in range(4):
        status, data = http("POST", "/api/ingest_batch", {}, base=base)
        assert status == 200 and data.get("ok"), f"setup batch {k} failed: {status} {data}"
        ids = [r["index"] for r in data["ingested"]]
        assert ids == list(range(8 * k, 8 * k + 8)), f"setup range {ids}"
    st = http("GET", "/api/status", base=base)[1]
    check("前置 4 批后 frame_count=32、样例 sent=32",
          st["frame_count"] == 32 and st["scenario"]["sent"] == 32,
          f"fc={st['frame_count']} sent={st['scenario']['sent']}")

    barrier = threading.Barrier(2)
    outcomes: dict[str, dict] = {}

    def worker(name: str):
        barrier.wait(timeout=10)
        try:
            status, data = http("POST", "/api/ingest_batch", {}, timeout=30, base=base)
            outcomes[name] = {"status": status, "data": data}
        except Exception as exc:  # noqa: BLE001
            outcomes[name] = {"status": 0, "error": repr(exc)}

    threads = [threading.Thread(target=worker, args=("page-A",)),
               threading.Thread(target=worker, args=("page-B",))]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    wall = time.time() - t0

    check("两个并发请求均返回", len(outcomes) == 2 and all(not t.is_alive() for t in threads),
          f"outcomes={ {k: v.get('status') for k, v in outcomes.items()} }")
    for name, out in outcomes.items():
        check(f"{name} 送批成功 HTTP 200", out.get("status") == 200 and out.get("data", {}).get("ok"),
              f"out={str(out)[:300]}")

    sets = {}
    for name, out in outcomes.items():
        ids = [r["index"] for r in out.get("data", {}).get("ingested", [])]
        sets[name] = ids
        check(f"{name} 回执 8 帧且帧号连续", len(ids) == 8 and ids == list(range(ids[0], ids[0] + 8)),
              f"ids={ids}")
    union = sorted(i for ids in sets.values() for i in ids)
    check("两批帧号并集恰为 32..47", union == list(range(32, 48)), f"union={union}")
    check("两批帧号互不重叠（无同一帧号回执）",
          len(sets.get("page-A", [])) + len(sets.get("page-B", [])) == len(set(union)),
          f"A={sets.get('page-A')} B={sets.get('page-B')}")
    order = [tuple(sets["page-A"]), tuple(sets["page-B"])]
    check("两批分别占据 [32,40) 与 [40,48)",
          set(order) == {tuple(range(32, 40)), tuple(range(40, 48))}, f"order={order}")
    print(f"  并发耗时 {wall:.3f}s；A={sets.get('page-A')} B={sets.get('page-B')}")

    st = http("GET", "/api/status", base=base)[1]
    cur = snapshot(st)
    check("并发后 frame_count=48", cur["frame_count"] == 48, f"fc={cur['frame_count']}")
    check("样例进度随批更新到 48/48（送完）",
          st["scenario"]["sent"] == 48 and st["scenario"]["exhausted"] is True,
          f"scenario={st['scenario']}")
    check("最终帧序为 0..47", cur["indices"] == list(range(48)), f"indices={cur['indices'][:10]}...")
    check("漏帧标记与依次送入一致 [19,20,35,42,43]", cur["missing"] == ref["missing"],
          f"missing={cur['missing']} ref={ref['missing']}")
    check("告警帧与依次送入完全一致", cur["alerts"] == ref["alerts"],
          f"concurrent={cur['alerts']} ref={ref['alerts']}")
    max_score_diff = max(abs(a - b) for a, b in zip(cur["scores"], ref["scores"]))
    check("逐帧分数与依次送入一致（最大偏差 <1e-12）", max_score_diff < 1e-12, f"max_diff={max_score_diff}")
    check("逐帧告警标志与依次送入一致", cur["alert_flags"] == ref["alert_flags"], "alert flags differ")
    check("发布批次记录为 6 批且区间连续",
          [b["base"] for b in st["batches"]] == [0, 8, 16, 24, 32, 40]
          and [b["count"] for b in st["batches"]] == [8] * 6,
          f"batches={[(b['base'], b['count']) for b in st['batches']]}")


# --------------------------------------------------------------------- C
def trial_pause_visibility(base: str):
    print("\n== C. 一批暂停时另一页刷新仍见最近完整发布 ==")
    load_sample(base)
    status, data = http("POST", "/api/debug/batch/pause", base=base)
    check("布防暂停返回 ok", status == 200 and data.get("ok") and data["gate"]["armed"] is True,
          f"status={status} data={data}")

    worker_outcome: dict = {}

    def send_one():
        try:
            st, d = http("POST", "/api/ingest_batch", {}, timeout=60, base=base)
            worker_outcome["status"] = st
            worker_outcome["data"] = d
        except Exception as exc:  # noqa: BLE001
            worker_outcome["error"] = repr(exc)

    t = threading.Thread(target=send_one)
    t.start()

    paused = False
    gate_info = None
    deadline = time.time() + 10
    while time.time() < deadline:
        _, g = http("GET", "/api/debug/batch", base=base)
        gate_info = g.get("gate", {})
        if gate_info.get("paused"):
            paused = True
            break
        time.sleep(0.05)
    check("送批请求在发布前进入暂停态", paused, f"gate={gate_info}")
    if gate_info.get("batch"):
        check("挂起批次帧号为 0..7", gate_info["batch"]["indices"] == list(range(8)),
              f"batch={gate_info['batch']}")

    refresh_times = []
    for _ in range(3):
        t0 = time.time()
        st_status, st = http("GET", "/api/status", timeout=5, base=base)
        refresh_times.append(time.time() - t0)
        check("暂停期间刷新 /api/status 为 200", st_status == 200, f"status={st_status}")
        check("暂停期间仍只见旧发布 frame_count=0", st["frame_count"] == 0,
              f"frame_count={st['frame_count']}")
        check("暂停期间样例进度停在最近发布 0/48", st["scenario"]["sent"] == 0,
              f"sent={st['scenario']['sent']}")
        check("暂停期间无新告警/无批次记录", st["alerts"] == [] and st["batches"] == [],
              f"alerts={st['alerts']} batches={len(st['batches'])}")
        time.sleep(0.1)
    check("暂停期间状态刷新均秒回（<2s）", all(dt < 2.0 for dt in refresh_times),
          f"times={[round(x, 3) for x in refresh_times]}")

    status, data = http("POST", "/api/debug/batch/resume", base=base)
    check("恢复接口返回 ok 且 paused=false", status == 200 and data.get("ok")
          and data["gate"]["paused"] is False, f"data={data}")

    t.join(timeout=15)
    check("被挂起的送批请求恢复后完成", not t.is_alive() and worker_outcome.get("status") == 200
          and worker_outcome.get("data", {}).get("ok"), f"outcome={worker_outcome}")
    ids = [r["index"] for r in worker_outcome.get("data", {}).get("ingested", [])]
    check("恢复后该批回执帧号 0..7", ids == list(range(8)), f"ids={ids}")

    st = http("GET", "/api/status", base=base)[1]
    check("恢复发布后 frame_count=8、样例 sent=8",
          st["frame_count"] == 8 and st["scenario"]["sent"] == 8,
          f"fc={st['frame_count']} sent={st['scenario']['sent']}")
    check("恢复后闸门回到空闲", st["gate"]["paused"] is False and st["gate"]["armed"] is False,
          f"gate={st['gate']}")


# --------------------------------------------------------------------- D
def trial_six_way_burst(base: str, ref: dict, rounds: int = 3):
    print(f"\n== D. 六页同时点“送入一批”（样例六批同发）× {rounds} 轮 ==")
    for r in range(rounds):
        load_sample(base)
        barrier = threading.Barrier(6)
        outcomes: dict[int, tuple] = {}

        def worker(i: int):
            barrier.wait(timeout=10)
            code, data = http("POST", "/api/ingest_batch", {}, timeout=30, base=base)
            outcomes[i] = (code, [x["index"] for x in data.get("ingested", [])], data.get("ok"))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        wall = time.time() - t0

        all_ids = sorted(i for _, ids, _ in outcomes.values() for i in ids)
        ok_all = len(outcomes) == 6 and all(code == 200 and ok for code, _, ok in outcomes.values())
        check(f"第 {r + 1} 轮：6 个并发请求全部成功", ok_all, f"outcomes={ {i: v[0] for i, v in outcomes.items()} }")
        check(f"第 {r + 1} 轮：六批帧号构成 0..47 的连续划分（无重叠）", all_ids == list(range(48)),
              f"all_ids={all_ids}")
        st = http("GET", "/api/status", base=base)[1]
        scores = [f["score"] for f in st["frames"]]
        max_diff = max(abs(a - b) for a, b in zip(scores, ref["scores"]))
        check(f"第 {r + 1} 轮：最终分数/告警与依次送入完全一致（max_diff={max_diff:.2e}，{wall * 1000:.1f}ms）",
              max_diff < 1e-12 and st["alerts"] == ref["alerts"]
              and [f["alert"] for f in st["frames"]] == ref["alert_flags"],
              f"max_diff={max_diff} alerts={st['alerts']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="批量收帧交错/坏帧/暂停试跑")
    parser.add_argument("--base-url", default=DEFAULT_BASE, help="演练页地址")
    parser.add_argument("--spawn", action="store_true", help="自行启动 python -m app.server")
    args = parser.parse_args()

    proc = None
    base = args.base_url
    if args.spawn:
        print(f"启动本地服务：{sys.executable} -m app.server（cwd={REPO_ROOT}）")
        proc = start_server()
        base = DEFAULT_BASE
    elif not wait_ready(base):
        print(f"无法连接 {base}，请先 `docker compose up --build` 或 `python -m app.server`")
        return 2

    try:
        ref = sequential_reference(base)
        trial_bad_frame_resend(base, ref)
        trial_concurrent(base, ref)
        trial_pause_visibility(base)
        trial_six_way_burst(base, ref)
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    print(f"\n==== 试跑完成：{_checks} 项检查，{len(_failures)} 项失败 ====")
    if _failures:
        for f in _failures:
            print("  FAIL:", f)
        return 1
    print("全部通过：坏帧重送、交错送批一致性、暂停可见性均符合预期。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
