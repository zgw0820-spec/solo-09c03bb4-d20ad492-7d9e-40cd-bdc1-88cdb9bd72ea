# 灰度缺陷检测 · 共享内存两槽交接演示

固定尺寸的 8 位灰度 PNG 从网页提交，FastAPI 接单，NumPy 跑一个**固定权重**的
检测模型产出缺陷掩膜；掩膜写入两个共享内存槽，由本机复核进程领取后读取。

支持两种存储模式（启动时通过 `MASK_COMPACT_MODE` 选择，原始模式行为完全保留）：

- **原始模式（raw，默认）**：启动即创建两个固定大小命名段，掩膜按每像素一字节存放。
- **紧凑模式（compact）**：每单仍先 `reserve()` 占槽再推理；空闲槽不持有共享段，
  只有产出掩膜后才按编码长度创建段。段长上限为 `ceil(像素数 / 8)` 字节；
  若按行展开不超过 16 个同色游程，还可使用游程编码且段长不超过 128 字节。

## 需求对照

| 需求 | 实现 |
| --- | --- |
| 网页提交固定尺寸灰度图 | `GET /` 演示页；`POST /api/inspect` 只接受 64×64、mode `L` 的 PNG |
| FastAPI 接单 | `app/main.py` |
| NumPy 固定权重模型 | `app/model.py`，3×3 高通卷积 + 固定阈值，无训练/无持久化 |
| 两个共享内存槽 | `app/slots.py`，容量 2 的槽位状态机 |
| 可配置紧凑模式、保留原始模式 | `MASK_COMPACT_MODE=on`；编解码在 `app/compact.py` |
| 先占槽再推理 | 两种模式都在推理前 `reserve()`，满槽返回 429 且模型不运行 |
| 紧凑模式按编码长度按需分配段 | `commit()` 时才创建 `前缀-槽-g代际` 命名段，大小即编码长度 |
| 段长 ≤ ceil(像素/8) | 位打包（packed）每像素 1 bit，MSB 优先，尾部补零 |
| ≤16 游程且段长 ≤128 B | 游程编码（rle）：起始色 1 B + 游程数 u16 + 各游程 u16 |
| HTTP 接口沿用原字节/大小/摘要/统计 | 流式与整张读取返回的仍是原 0/255 掩膜字节，摘要恒为原掩膜 SHA-256 |
| 任意偏移/长度块读与原掩膜一致 | `read_chunk` 在紧凑模式只解码请求区间（慢读只展开当前块） |
| 复核进程直接读共享段 | `app/reviewer.py` 凭领取信息打开 `/dev/shm` 段，边解码边算摘要 |
| 读完核对摘要 | 全程对原掩膜字节增量 SHA-256，读完才与 claim 摘要比对 |
| 紧凑模式推理/发布失败退回本单 | 模型异常或段分配失败都 `abort()`，槽位归还且不留段 |
| 过期/读完/断开归还槽位 | 惰性回收 + sweeper；流响应 `finally` 释放；段随槽位 unlink |
| 迟到释放不影响新掩膜 | token + result 代际校验；紧凑段名含代际，旧释放为空操作 |
| 慢读时空槽照常接单 | 占槽与推理解耦，仅一个槽 held 时另一槽可发布新单 |
| 网页可看实际段长并领取试读 | 结果区显示编码/实际段长/压缩比，槽位区显示各段占用 |
| Docker Compose 启动紧凑模式网页+复核 | `docker-compose.yml` 两服务均设 `MASK_COMPACT_MODE=on` |

## 槽位状态机

```
free --reserve--> reserved --commit--> published --claim--> held
  ^                  |                    |                   |
  |                abort          过期未领回收            release
  +------------------+--------------------+-------------------+
```

- **reserve 先行**：满槽时在推理之前就返回 429，保证“满槽不跑模型”。
  紧凑模式下 reserve 只占逻辑槽位，不创建任何共享段。
- **published**：只能领一次，且必须在 `expires_at` 前；过期由惰性回收或 sweeper
  清空。原始模式清零固定段，紧凑模式直接 unlink 按单创建的段。
- **held**：跨过发布期限仍然可读；只在读完/断开/显式释放时归还。
- **迟到释放**：用 `claim_token` 做代际校验，旧 token 的释放是空操作；
  紧凑模式段名带代际（`前缀-槽-g代际`），新掩膜一定落在新段上。
- **兜底**：`held` 若长时间无任何读取（默认 120 s，可关），视为读者已死并回收，
  避免进程崩溃永久占槽；每次读取都会刷新该计时，正常慢读不会被误杀。

## 紧凑编码（`app/compact.py`）

掩膜是二值图（0 与 255），按行展开后有两种编码，提交时选更短的可用编码：

| 编码 | 布局 | 大小约束 |
| --- | --- | --- |
| `packed` | 每像素 1 bit，MSB 优先，末字节补零 | 恰好 `ceil(像素数 / 8)` |
| `rle` | 起始色 1 B、游程数 uint16（小端）、各游程长度 uint16 | 仅当游程 ≤ 16；整体 ≤ 128 B |

- 64×64 掩膜的段长上限是 512 B（原始模式需 4096 B）；全空/全满等平整掩膜
  通常 RLE 到个位数字节。
- 解码支持区间展开：`decode_span(..., start, end)` 只还原请求的掩膜字节窗口，
  API 的块读和复核进程的慢读因此都不会一次性展开整张掩膜。
- 摘要（`digest`）始终针对**原始 0/255 掩膜字节**计算，与存储模式无关。

## 运行

### Docker Compose

```bash
docker compose up --build
# 网页： http://localhost:8000/
```

`api` 与 `reviewer` 通过 `ipc: shareable` / `ipc: service:api` 共享 IPC 命名空间，
因此复核进程能看到 API 在 `/dev/shm` 下创建的段。原始模式为 `gsbmask-0`、
`gsbmask-1`；紧凑模式为按单命名的 `gsbmask-<槽>-g<代际>`，释放即删除。

### 本机直接跑

```bash
pip install -r requirements.txt
# 紧凑模式：
MASK_COMPACT_MODE=on MASK_TTL_SECONDS=8 MASK_SHM_PREFIX=gsbdemo \
    uvicorn app.main:app --port 8000
# 另开终端（复核进程通过领取信息识别编码，不依赖该开关，但建议保持一致）：
MASK_COMPACT_MODE=on MASK_SHM_PREFIX=gsbdemo python -m app.reviewer \
    --base-url http://127.0.0.1:8000 --chunk 512 --delay-ms 200
# 原始模式：不设 MASK_COMPACT_MODE（或设为 off）即可
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/inspect` | 上传 PNG，返回 `result_id` / `slot` / `digest` / `stats` / `encoding` / `segment_size` |
| GET | `/api/results` | 当前可领取的结果（含编码与实际段长） |
| GET | `/api/results/{id}` | 单个结果状态 |
| POST | `/api/results/{id}/claim` | 领取一次，返回 `claim_token`、段名、编码与段长 |
| GET | `/api/results/{id}/stream` | 按块慢读（`chunk_size`、`delay_ms`），输出恒为原掩膜字节 |
| GET | `/api/results/{id}/mask` | 整张读取（仍算一次领取） |
| POST | `/api/results/{id}/release` | 释放，body：`{"claim_token": "..."}` |
| GET | `/api/state` | 槽位状态、编码、实际段长、事件、模型运行次数 |

紧凑模式只新增 `encoding`（`raw` / `packed` / `rle`）与 `segment_size` 字段及
`X-Mask-Encoding`、`X-Mask-Segment-Size` 响应头；原有的 `size`、`digest`、
`stats` 与字节流内容在两种模式下语义完全一致。

错误码：`invalid_image`(400)、`payload_too_large`(413)、`slots_full`(429)、
`model_failed`(500)、`already_claimed`/`claim_not_held`(409)、`not_claimable`(410)。

## 配置

| 环境变量 | 默认 | 含义 |
| --- | --- | --- |
| `MASK_WIDTH` / `MASK_HEIGHT` | 64 / 64 | 固定尺寸 |
| `MASK_TTL_SECONDS` | 10 | 发布后领取期限 |
| `MASK_SLOT_CAPACITY` | 2 | 槽位数量 |
| `MASK_COMPACT_MODE` | `off` | `on/true/1` 启用紧凑模式；`off` 为原始模式 |
| `MASK_SHM_PREFIX` | 随机 | 共享内存段前缀（API 与复核进程须一致） |
| `CLAIM_IDLE_TIMEOUT_SECONDS` | 120 | 已领但无读取的回收时限，`none` 关闭 |
| `MAX_UPLOAD_BYTES` | 1 MiB | 上传上限 |

## 测试

```bash
python -m pytest tests -q          # 74 个单元/接口/复核测试
python -m scripts.e2e_demo         # 真 uvicorn + HTTP 的端到端自测（含紧凑场景）
```

测试文件：

- `tests/test_compact_codec.py`：打包/RLE 编解码、128 B 与 `ceil(pixels/8)`
  上限、16 游程边界、任意区间展开、损坏载荷拒绝。
- `tests/test_compact_slots.py`：按需建段、段长上限、跨字节块读、摘要恒为原
  掩膜、过期/空闲/释放/失败回收段、代际段名与迟到释放、慢读并行接单。
- `tests/test_compact_api.py`：紧凑模式 HTTP 全链路、429 不跑模型、失败归还、
  槽位复用。
- `tests/test_reviewer_compact.py`：真实复核代码直读共享段、边解码边算 SHA-256、
  读完核对摘要并释放。
- 原有 `tests/test_api.py` 等在两种模式下均保持通过。

## 已知限制 / 未完成项

- 领取状态保存在 **API 进程内存**（`SlotManager`）；API 重启后已发布结果丢失。
  原始模式的固定段会重新初始化；紧凑模式的按单段若残留会在下次同名创建时清理，
  不会留下脏数据。
- 紧凑编码是二值编码：非零像素统一还原为 255（模型掩膜本身只产生 0/255）。
- 单进程假设：槽位锁是进程内 `threading.Lock`，多 worker（`uvicorn --workers >1`）
  会各自创建同名段而互相冲突，当前只支持单 worker；横向扩展需要独立的协调层。
- 复核进程的失败重试：`--max-results` 只用于演示/测试；生产需外部监督
  （`restart: unless-stopped` 只在进程退出时生效）。
- 未做鉴权与 TLS；仅面向本机/受信网络的演示。
- 没有前端端到端自动化测试（页面 JS 只做了语法检查），仅通过接口测试覆盖逻辑。
