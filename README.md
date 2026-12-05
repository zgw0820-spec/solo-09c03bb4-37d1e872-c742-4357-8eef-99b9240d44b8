# BN 统计重估服务（质检线换相机后的分类器校准）

质检线更换相机后特征分布漂移，需要用新画面特征重估分类器两层批归一化（BN）的
统计量。服务基于 **FastAPI + NumPy**，模型权重固定，只更新 BN 统计。

## 网络结构与校准语义

```
特征 x (N,8) → BN1 → ReLU → BN2 → 固定线性头 (8→3) → logits
```

- 权重（两层的 γ/β 与线性头）由固定随机种子生成，进程内只读，校准永不修改。
- 每层用**全部样本**计算该层**归一化前输入**的逐通道均值与**总体方差**
  （ddof=0，流式 `sum`/`sumsq` 累加，`var = E[x²] − mean²`，float64）。
- 第二层的输入 = 用**第一层新统计**做 BN1 前向 + ReLU 后的激活（第二遍重算）。
- 版本号从 1 开始；校准中推理照常返回旧版；两层新统计在 `StatsStore.commit`
  的一把锁内同时替换并升版号——只有整轮成功才升一次版，失败或中止沿用原版。
  `finalize` 先构建完整回包再提交，提交之后不再执行可能失败的操作。

## 会话占用与生命周期（本次修复重点）

同一时刻**只允许一轮校准**（`CalibrationManager._active`）。会话状态机：

```
open ──finalize──▶ finalizing ──▶ committed   （升一次版）
  │                    └───────▶ failed      （沿用原版）
  └──abort──────▶ aborting ────▶ aborted     （沿用原版）
```

规则（都有回归测试，见 `tests/session_lifecycle_test.py`）：

- **只有真正结束一轮的请求才释放占用位。** 被拒绝的操作（空轮结算、重复结算、
  中止、开新轮）返回 409，且**不**动占用位。
- 空轮结算被拒（409）后会话**仍是 `open`**：值班员可在**原会话**继续补传特征再
  结算，也可直接中止；期间 `start` 仍返回 409。
- 一轮处于 `finalizing` / `aborting` 时：重复结算、中止、开新轮**全部 409**。
- **清理先于让位**：成功、计算失败、主动中止三条路径都先删本轮临时文件，再把
  会话标为终态；`CalibrationManager` 仅在会话终态后、持锁清空 `_active`。因此
  下一轮启动时，上一轮的临时文件一定已经清理完毕。
- 成功只升一次版；计算失败/中止不提交任何一层，`/model` 与 `/infer` 沿用原版。
  新统计提交前推理始终用旧版（`/infer` 每次请求先快照 `(version, stats)`）。

## 内存额度模型

- 环境变量 `MAX_ACTIVATION_ROWS`：内存中同时留存的**激活行数**硬上限
  （compose 中故意设小为 64，便于演示整批放不下的场景）。
- `ActivationLedger` 对每次二维激活块（行×通道）记账，超限直接抛错；
  **计算过程中的临时激活同样占额度**（如平方缓冲 `sq = chunk*chunk`）。
- 分块行数 `chunk_rows = (额度 − 8) // 3`：第二遍峰值同时持有 3 个块
  （输入块 + BN1 输出块 + 平方临时块），第一遍 2 个块，落盘 1 个块；
  预留 8 行给固定数量的逐通道向量（均值/方差/累加器，不视为激活）。
- 放不下的整批特征：按 `chunk_rows` 分片写入会话临时目录的 `.npy`
  （`open_memmap`），之后用 `mmap` 分块读回统计，整批从不驻留内存。
  写入字节数累计为 `temp_file_bytes`，会话结束（成功/失败/中止）即清理。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/model` | 当前版号、两层统计、额度配置 |
| POST | `/infer` | 推理，回包含 `version`、`logits`、`predictions`（分块前向） |
| POST | `/calibration/start` | 开启校准轮（同时只允许一轮，否则 409） |
| POST | `/calibration/{sid}/batches` | 提交一批特征（可多次） |
| POST | `/calibration/{sid}/finalize` | 结算并原子提交；`fail_after_layer1` 为演示用故障注入 |
| POST | `/calibration/{sid}/abort` | 中止并清理 |
| GET | `/calibration/{sid}` | 会话状态（含已结束会话） |

`finalize` 成功回包：`version`、`layer1/layer2` 新统计（mean/var）、
`peak_activation_rows`（激活峰值行数）、`layer1_computed_rows`
（首层实际计算行数）、`temp_file_bytes`（临时文件写入字节数）。

`finalize` 请求另有两个**演示专用**字段（生产应移除）：

- `fail_after_layer1: bool`：第一层统计算完、提交之前注入故障 → 500，不提交。
- `demo_hold_ms: int`（0–5000，默认 0）：把本轮保持在 `finalizing` 状态最多 5
  秒，便于用并发请求演示 409。上限在服务端强制，`CalibrationSession` 也会截断。

错误码：状态冲突/空轮/重复操作 → **409**；注入故障/计算失败 → **500**；
未知会话 → **404**；请求体维度错误 → **400**。

## 启动

```bash
docker compose up -d --build     # 额度 64 行，端口 8000
./scripts/demo.sh                # 完整 API 演示（场景 S + A + B + C）
pip install -r requirements-dev.txt   # 仅本地跑测试需要（TestClient 依赖）
python3 tests/selftest.py        # 进程内自测（42 项断言）
python3 tests/session_lifecycle_test.py  # 会话占用/并发回归（41 项断言）
```

本地不起容器时等价命令：
`MAX_ACTIVATION_ROWS=64 TEMP_DIR=/tmp/bn_calib_tmp uvicorn app.main:app`
（先在当前 Python 环境安装 `requirements.txt`。）

## 演示说明（scripts/demo.sh）

- **场景 S（空轮补传 / 中止）**：`start` 后不传特征直接 `finalize` → 409，
  会话仍为 `open`；此时 `start` 仍 409；向**同一会话**补传 40 行后 `finalize`
  → 200 且版号 +1。另一个空轮同样结算被拒后可 `abort` → 200。
- **场景 A（整批激活放不下）**：额度 64 行、分块 18 行，连续上传 3 批 ×
  150 行（共 450 行 ≫ 64）。每批分片落盘后流式累加；上传间隙调 `/infer`
  可见仍返回旧版号。`finalize` 后两层统计一起生效，版号 +1。
- **场景 B（首层算完后失败）**：新一轮上传 1 批后以
  `{"fail_after_layer1": true}` 结算，在第一层统计算完、提交之前注入故障
  → HTTP 500，不提交任何一层；随后 `/model` 与 `/infer` 仍是上一版号，
  logits 与故障前完全一致；临时文件已清理，会话状态可查（`failed`），
  下一轮 `start` → 201。
- **场景 C（并发结算）**：用 `{"demo_hold_ms": 1500}` 让第一次 `finalize`
  停留在 `finalizing`；期间重复 `finalize`、`abort`、`start` 各回 409；
  放行后首次 `finalize` 仍 200、只升一次版、临时文件已清理，随后 `start` → 201。

## 实测结果（本环境实跑，非推断）

自测 `python3 tests/selftest.py`：**42/42 通过**，要点：

- 分块流式统计与暴力 NumPy 全量计算一致（rtol=1e-10）：两层 mean、
  总体方差、以及"第二层输入用第一层新统计 + ReLU"的语义均逐元素吻合。
- 峰值激活行数 = 3 × chunk_rows ≤ 额度；首层实际计算行数 = 全部样本数。
- 临时文件字节数 = Σ(128 字节 npy 头 + 行数×8×8)；结算/失败后临时目录为空。
- 校准中推理返回旧版号；注入故障后版号不变、logits 与故障前逐位一致。

会话回归 `python3 tests/session_lifecycle_test.py`：**41/41 通过**，覆盖：

- 空轮结算 409 后会话仍 `open`、`start` 仍 409、原会话补传后结算成功且只 +1；
  空轮结算被拒后同一会话 `abort` 成功并清理。
- 结算进行中（`finalizing`）重复结算/中止/开新轮均 409；进行中的结算仍 200，
  版号与 `/model` 一致（未被后来的轮次覆盖）。
- 中止进行中（`aborting`）重复中止/结算/开新轮均 409，期间临时文件仍在，
  中止返回后已清理。
- `finalize` 与 `abort` 并发竞争：恰好一个 200、一个 409，无临时残留。
- 成功 +1；故障/中止版本不变且临时文件清理；进行中推理仍返回旧版号。

`MAX_ACTIVATION_ROWS=64` 实跑 demo（3×150=450 行，真实 uvicorn + curl）：

- 上传阶段峰值 36 行（2 块 × 18），finalize 峰值 **54 行**（3 块 × 18）≤ 64；
- `layer1_computed_rows = 450`（每样本恰好过一次首层前向）；
- `temp_file_bytes = 29184`（3 × 9728）；版号 1 → 2 → 3 → 4；
- 故障轮：HTTP 500 `"nothing committed"`，`/model`、`/infer` 保持原版号，
  推理 logits 与故障前完全相同，临时目录清空；
- 并发轮：重复 finalize/abort/start 三个 409 与首次 200 均按预期返回。
- 演示共出现 409 六次、500 一次，均对应上面说明的拒绝/故障路径。

## 未完成 / 边界说明

- **本环境无 Docker 守护进程**，`docker compose up` 未实跑；Dockerfile /
  compose 已静态核对（YAML 解析通过、路径与启动命令和本地实测命令一致），
  应用用与容器完全相同的环境变量（`MAX_ACTIVATION_ROWS=64`、
  `TEMP_DIR=` 临时目录）和启动命令（真实 uvicorn + curl）完整验证过。
  `docker compose build` / `up` 需在有 Docker 的机器上补跑。
- 内存额度只统计服务内部物化的 NumPy 激活块；请求 JSON 解析（Python
  列表）属传输层开销，不计入激活行数（README 明示的边界）。
- 方差用 `E[x²]−mean²` 单遍累加，float64 下对演示规模足够；极端量纲场景
  可换 Welford 两趟算法（会多一趟 IO）。
- 单实例设计：同时只允许一轮校准；多副本部署需把会话/统计移到共享存储。
- 故障注入 `fail_after_layer1` 与 `demo_hold_ms` 是演示接口，生产应移除或加鉴权。
- 会话状态为进程内内存对象；进程重启后历史会话丢失，临时目录可能残留
  （未做启动时清理）。
