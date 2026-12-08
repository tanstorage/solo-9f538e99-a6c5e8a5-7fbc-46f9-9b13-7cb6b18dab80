# 振动监测漏帧补算演练台

漏帧时以零向量继续判分；实测值逐帧补交后，按"每步最多 K 帧"限步补算，
追齐全部已接收帧才原子地一并更新分数与告警，并给出新增/撤回告警清单。
判分模型为固定权重的循环神经网络（NumPy，float64）。

**批量收帧已修复为整批事务**：一批振动帧先整批校验、影子判分，全部成功
后才在同一临界区一次性发布帧列表、隐状态缓存、分数、告警与样例进度；
末尾坏帧不再留下前几帧，失败批次不占帧号、不推进样例进度，修好后可整批
重送。多页面并发送批由锁串行化，各回执帧号连续、互不重叠，最终结果与
依次送入逐位一致。另提供本地"暂停/恢复一次送批判分"的演练闸门，暂停
期间另一页刷新仍看到最近一次完整发布。

## 启动

```bash
docker compose up --build   # 打开 http://localhost:8000
```

本地直跑：`pip install -r requirements.txt && python -m app.server`
（服务以 `threaded=True` 启动，支持并发页面与暂停期间的状态刷新）

自测：`python -m pytest tests -q`（当前 24 项全部通过）

批量收帧专项试跑（坏帧重送 / 交错送批 / 暂停可见性 / 六页同发）：

```bash
# 方式一：先启动服务，再在宿主机跑（脚本仅用标准库）
python scripts/trial_batch.py --base-url http://127.0.0.1:8000

# 方式二：脚本自行拉起 python -m app.server
python scripts/trial_batch.py --spawn

# 方式三：容器内对本容器服务试跑
docker compose exec web python scripts/trial_batch.py
```

## 批量收帧修复说明（2026-12-08）

### 原缺陷（基线复现）

1. **坏尾帧导致半批落库**：旧 `Engine.ingest_batch` 边判分边 `append`
   已发布列表。一批 8 帧中末尾帧维度错误时，前 7 帧（实测复现为前 2 帧
   有效载荷即已写入）已经进入帧列表/隐状态/分数/告警；接口返回 400，
   刷新页面却能看到这批"前面已算的帧和告警"。
2. **并发送批帧号错乱/重复**：样例 `Scenario.next_batch()` 先推进
   `sent`，引擎又按循环内 `len(self.values)` 逐帧取号，且全程无锁。
   两个页面同时点「送入一批」（threaded 服务下两请求交错）会出现
   两回执同一帧号、帧序与样例顺序错位。
3. 服务未开多线程，一个挂起的送批请求会阻塞所有其它请求，无法演练
   "一批判分暂停时另一页刷新"。

### 修复内容

- **`app/engine.py` — 事务化 `ingest_batch`**
  - `_prepare_frame` 对整批逐帧归一化与校验：非对象帧、缺 `values`、
    无法转数值、维度不符（应为 4）、`NaN/Inf`、空批均抛 `ValueError`，
    且发生在任何状态写入之前。
  - 整批从**当前已发布尾隐状态**在局部影子序列上续算，得到整批
    `values/states/scores/alerts/回执`；全部成功后才在 `_view_lock`
    内一次性 `extend` 五个已发布序列并追加 `batch_commits` 记录。
  - 帧号在发布时按 `base = len(self.values)` 连续分配（沿用原接口：
    引擎不采纳载荷里的 `index`，帧号永远由服务端序列分配）。任何一帧
    失败，已发布视图与帧号游标完全不变。
  - 新增 `threading.RLock` 事务锁 `engine.lock`：批事务串行；
    `step/backfill/config/reset/load_sample` 的服务端调用也纳入同一锁。
  - 新增 `BatchPauseGate` 演练闸门与 `status()["gate"]`、
    `status()["batches"]`；`status()` 只取短暂的视图快照锁、不持有
    事务锁，故批暂停在发布前检查点时刷新立即返回旧发布。
- **`app/scenario.py`**：新增 `peek_next_batch()`（生成下一批但不推进
  `sent`）；`next_batch()` 改为基于它的"取批 + 推进"，旧行为不变。
- **`app/server.py` — 原子认领-发布-进度提交**
  - `POST /api/ingest_batch` 在 `engine.lock`（可重入）内完成
    `peek 样例批 → engine.ingest_batch 整批发布 → scenario.sent 推进`，
    三者对其它送批请求构成一个串行事务；失败时 `sent` 从未推进，
    同一批可原样重送。
  - 失败响应为 400 且携带最近一次完整 `status`（含 `frames`），页面
    `run()` 会据此重渲染，不再停留在半批状态。
  - 成功响应新增 `batch: {base, count, indices}`，回执字段不变。
  - `app.run(..., threaded=True)`，并发请求与暂停期刷新不再互相阻塞。
  - 新增本地演练接口 `GET /api/debug/batch`、
    `POST /api/debug/batch/pause`（下一批发布前一次性挂起）、
    `POST /api/debug/batch/resume`；支持环境变量 `BATCH_GATE=arm`
    启动自动布防（重置/载入样例后仍保持布防）。
- **`app/templates/index.html`**：新增「⏸ 暂停下一批 / ▶ 恢复送批」
  按钮与闸门状态行（1.5s 轻量轮询）；状态区显示原子发布批次数、最近
  帧号区间与闸门状态；「送入一批」成功提示回执连续帧号区间与本批告警
  数；坏批时表格/统计回退为最近完整发布。
- **`docker-compose.yml` / `Dockerfile`**：Compose 透传
  `BATCH_GATE`（默认 `off`）并加 `/api/status` 健康检查；镜像补充
  拷贝 `conftest.py` 与 `scripts/`。
- **测试与试跑脚本**：新增 `tests/test_batch_atomic.py`（14 项）与
  `scripts/trial_batch.py`（标准库 HTTP 端到端，63 项检查）、
  根/ `tests/conftest.py` 保证任意方式启动 pytest 都能导入 `app`。

### 本地暂停 / 恢复一次送批判分（三种方式）

1. **页面**：载入样例后点「⏸ 暂停下一批」布防 → 点「送入一批」，
   该请求停在"整批判分完成、原子发布前"，状态区显示挂起帧号；
   另开标签页刷新可见旧结果；点「▶ 恢复送批」后该批一次性发布。
2. **接口**：
   ```bash
   curl -X POST localhost:8000/api/debug/batch/pause
   curl -X POST localhost:8000/api/ingest_batch -H 'Content-Type: application/json' -d '{}' &
   curl localhost:8000/api/debug/batch          # paused=true, batch.indices=[0..7]
   curl localhost:8000/api/status             # frame_count=0、scenario.sent=0（旧发布）
   curl -X POST localhost:8000/api/debug/batch/resume
   ```
3. **环境变量（Docker/本地）**：`BATCH_GATE=arm docker compose up`
   或 `BATCH_GATE=arm python -m app.server`，载入样例后下一批自动挂起，
   用上面的 resume 接口或页面按钮恢复。

## 演练流程

1. **载入样例**：重置引擎，准备 48 帧确定性样例（漏帧预设为 19、20、35、42、43）。
2. **送入一批**：每批 8 帧连续编号；漏帧以零向量即时判分，告警随整批原子发布。
3. **补交实测值**：一次只补一帧（"从样例取实测值"可自动填充）；补交只登记、不改分。
4. **推进一步**：每步最多补算 K 帧（可在页面修改）。补算期间可继续"送入一批"，
   新帧仍按旧（已提交）序列判分，并自动纳入追齐范围。
5. **追齐提交**：游标追齐所有已接收帧时一次性提交，页面列出新增/撤回告警、
   实际补算帧数、历史隐状态缓存字节数（帧数 × 隐维 10 × 8B）与补算影子缓存字节数。
6. **模拟下一步失败**：注入后下一次"推进一步"返回失败、保留旧结果，可安全重试。
7. **从头校验**：用更正后的已提交序列从头推理，逐帧比对隐状态/分数/告警。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/load_sample` | 重置并载入样例（可带 threshold/max_step） |
| POST | `/api/ingest_batch` | 送入下一批；也接受 `{"frames": [...]}`；整批原子，失败 400 且不占帧号；成功返回 `ingested` 回执与 `batch.indices` |
| POST | `/api/backfill` | 补交一帧 `{index, values}`（仅漏帧、一次一帧） |
| GET  | `/api/truth/<i>` | 取样例第 i 帧真实值 |
| POST | `/api/config` | 设置每步补算上限 / 门限 |
| POST | `/api/step` | 推进一步补算；追齐时提交 |
| POST | `/api/fail_next` | 注入下一步失败 |
| GET  | `/api/verify` | 从头一致性校验 |
| GET  | `/api/status` | 全量状态（帧、告警、缓存字节、提交历史、`batches` 批发布记录、`gate` 闸门） |
| POST | `/api/reset` | 重置 |
| GET  | `/api/debug/batch` | 查看批量暂停闸门状态 |
| POST | `/api/debug/batch/pause` | 布防：下一批发布前挂起一次 |
| POST | `/api/debug/batch/resume` | 恢复挂起的批次 |

## 设计要点

- 隐状态全量缓存（每帧 10 维 float64 = 80B），补算从最早待生效帧的前一帧隐状态续算，
  不必从头重算；补交帧落在游标之前时会话自动回退到最早待生效帧。
- 提交前新帧一律按已提交尾隐状态判分；提交用影子缓存中的状态/分数整体替换
  `[start, end)` 区间，因此与更正后序列从头推理逐位一致（自测偏差 0.0）。
- 失败注入在步进前检查并消耗，不触碰任何状态，故失败天然保留旧结果。
- 批量收帧的原子性不依赖数据库/事务：单进程内用"影子计算 + 锁内一次性发布"
  实现；帧号与样例进度在同一把可重入锁内分配/提交，并发下等价于串行依次送批。

## 实测结果（2026-12-08，本次修复后复跑）

本机环境：Python 3.11.2 + NumPy 2.4.6 + Flask 3.1.3 + pytest 9.2.0（用户级安装）。

- `python -m pytest tests -q`：**24 项全部通过**（原 10 项补算/接口测试
  原样通过；新增 14 项覆盖坏帧七类变体、坏批重送等价、显式批并发分号、
  样例事务并发等价、闸门挂起可见性、HTTP 坏批 400、真实 threaded 服务器
  并发+暂停端到端）。连跑 3 次均 24 passed。
- `python scripts/trial_batch.py --spawn`：**63 项检查全部通过，退出码 0**
  （连跑 2 轮 54 项版本与最终 63 项版本均 0 失败）。关键实测：
  - **坏帧重送（A）**：8 帧批末尾维度错误 → HTTP 400、错误含"维度"；
    响应/`/api/status` 均为 `frame_count=0、batches=[]、alerts=[]、
    scenario.sent=0`；修好尾帧整批重送 → 回执 `[0..7]`，前 8 帧分数与
    依次送入参照最大偏差 `<1e-12`；其后单帧坏批仍被拒，再送好帧拿到帧号 8。
  - **交错送批（B）**：载入后先送 4 批（32 帧），样例剩 2 批；两线程
    屏障齐发 → 两请求均 200，回执各 8 帧且各自连续，实测一次
    `page-B=[32..39]、page-A=[40..47]`（锁顺序不固定，但内容随事务
    正确配对），并集恰为 `32..47`、无重叠；最终 48 帧序 `0..47`，
    告警 `[4,5,6,7,8,23,26,27,41,44]`、漏帧 `[19,20,35,42,43]`，
    逐帧分数与顺序参照**最大偏差 0.00e+00**，6 条批次记录区间
    `[0,8),[8,16),...,[40,48)`。
  - **暂停可见性（C）**：布防后首批在发布前挂起（闸门报告
    `indices=[0..7]` 及首尾分数）；挂起期间连续 3 次 `GET /api/status`
    均 200 且秒回，`frame_count=0、scenario.sent=0、alerts=[]`；
    resume 后挂起请求完成、回执 `[0..7]`，状态变为 8 帧 / sent=8。
  - **六页同发压力（D）**：6 线程同时送完样例六批，重复 3 轮，每轮
    6 请求全成功、帧号构成 `0..47` 连续划分、与顺序参照分数最大偏差
    `0.00e+00`，单轮并发墙钟约 11–14 ms。
  - **`BATCH_GATE=arm` 启动路径**：以该环境变量启动 `python -m app.server`，
    载入样例后闸门自动 `armed=true`；送批如期挂起且刷新见旧发布，
    resume 后回执 `[0..7]`、`pause_count=1`。
- **既有补算流程回归（HTTP 实跑）**：48 帧零填充告警仍为
  `[4-8, 23, 26, 27, 41, 44]`；补交 5 帧、门限 0.75、每步 5 帧，
  注入失败返回 500 且旧结果保留，随后 **6 步**追齐，提交实际补算
  **29 帧**，新增告警 `[22, 25, 42, 43]`、撤回 `[23, 27]`；
  `/api/verify` `match=true`、隐状态/分数最大偏差均为 `0.0`；
  缓存 `3840` 字节（48×10×8），提交后影子缓存 0。
- Compose YAML 已通过解析校验；Dockerfile 中 `COPY` 的全部上下文路径
  （`conftest.py`、`app/`、`tests/`、`scripts/`、`requirements.txt`）
  均存在；容器启动命令 `python -m app.server` 已在本机同版本
  Python 3.11 上以安装 `requirements.txt` 等价依赖的方式实际运行并通过
  上述全部 HTTP 试跑。

## 待补事项

- **本沙箱无 Docker CLI / daemon 且无 root（无 sudo）**，因此
  `docker compose up --build` 未在本机实际构建/运行；已做 YAML 解析、
  Dockerfile/上下文静态核对，并用本机 Python 3.11 + 声明依赖完整跑通
  同一启动命令与全部端到端试跑。在有 Docker 的环境执行
  `docker compose up --build` 后，建议再跑
  `docker compose exec web python scripts/trial_batch.py` 复核。
- 引擎为单进程内存态（Flask 开发服务器 threaded，单 worker）：刷新页面
  保留、重启即丢；多 worker/多副本部署需要把批事务与闸门换成共享存储/
  队列（当前 `engine.lock` 只在单进程内有效）。如需持久化可落盘
  commits/frames/batches。
- 演练闸门是本地调试手段：接口无鉴权、可任意暂停/恢复，仅限内网演练；
  生产化时应移除或加权限控制。
- 门限调整后历史告警标志按新门限重标，但不触发重新补算（演练口径，
  可按需扩展）。
- 未鉴权、未限流，仅限内网演练用途。
