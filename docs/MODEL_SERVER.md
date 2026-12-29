# 模型服务：自行部署 lightnav-serve

本技能不含模型代码。它通过一条 WebSocket 连接把相机帧和指令发给 **LightNav-0**，
模型以 `lightnav-serve` 的形式跑在另一台带 GPU 的算力主机上。本页说明如何自行构建、
启动并把这个地址填进部署清单。

技能侧的配置项只有一个：`server_url`，格式 `ws://HOST:PORT`，必须是 WebSocket 根地址，
不能带路径。地址缺失、协议不是 `ws://`/`wss://`、带了凭据或带了路径，启动都会直接失败。

## 1. 为什么服务要单独部署

- 模型需要 GPU，而 Ranger 上的 Jetson 已经跑满整套导航栈；
- 一条连接同一时刻只有一个请求在飞。模型单步耗时 200–300 ms 时答案间隔约 3–4 Hz，
  正好接近训练时的 4 Hz 节奏；把模型和机器人挤在同一台机器上会抢 CPU/GPU，破坏这个节奏；
- 服务只暴露一个 WebSocket 端点，机器人侧不需要任何模型依赖。

## 2. 从上游获取源码

上游把推理服务放在 `lightnav.serving.ws_server`，启动入口是 `lightnav-serve`。
按上游仓库的说明检出源码并安装依赖：

```bash
git clone <LIGHTNAV_UPSTREAM_REPO> lightnav
cd lightnav
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
```

上游的 `robot_deploy/src/vln_client` 与 `vln_mpc` 已经原样保存在本仓库的 `vendor/`
下，**不需要**再从上游单独取；只有服务端需要着自己构建。

## 3. 后端选择

`lightnav-serve` 的唯一必填配置是 `--backend`：

| 后端 | 说明 |
| --- | --- |
| `vllm_local` | **推荐**。本地 vLLM 推理，单步约 215 ms（p50），接近训练时的节奏。需要与上游 pin 一致的 `vllm==0.19.1`，版本不对时源码会直接报错并拒绝启动。 |
| `hf` | 纯 HuggingFace transformers 推理，更慢（0.3–0.6 s/步），用于没有 vLLM 环境时排障。 |

`--device` 只对 `hf` 后端生效；`vllm_local` 固定使用当前可见的第一块 GPU，
换卡要设置 `CUDA_VISIBLE_DEVICES`。

## 4. 启动

从上游仓库根目录启动（`<CHECKPOINT_DIR>` 指向上游说明里的模型权重目录）：

```bash
. .venv/bin/activate
setsid nohup lightnav-serve \
  --model_path <CHECKPOINT_DIR> --task vln --backend vllm_local \
  --host 0.0.0.0 --port 8051 \
  > serve.log 2>&1 < /dev/null &
```

`/dev/shm` 不可写时（某些机器上被其它挂载覆盖），在私有 mount namespace 里挂一个
tmpfs 再启动，不要去改宿主挂载：

```bash
unshare --user --map-root-user --mount --propagation private sh -c '
  mount -t tmpfs -o size=8G,mode=1777 tmpfs /dev/shm
  exec lightnav-serve --model_path <CHECKPOINT_DIR> --task vln \
    --backend vllm_local --host 0.0.0.0 --port 8051
'
```

## 5. 确认服务就绪

启动成功的判断标准不是"进程还在"，而是**能把一帧走完**。本仓库自带一个协议探针，
只走 WebSocket，不碰 ROS 和底盘：

```bash
python3 scripts/probe_lightnav_server.py --url ws://MODEL_HOST:8051 --frames 2
```

`MODEL_HOST` 换成实际主机名或 IP。探针会依次发 `login`、`reset`、若干次 `next`，
打印每帧的往返耗时和模型返回的 `stop`。能打印出耗时即表示服务可用。

## 6. 协议要点

一条连接、一次一个请求在飞，历史只存在服务端。动作只有三个：

```json
{"action": "login",  "data": {"clientId": "ranger-vln"}}
{"action": "reset",  "data": {}}
{"action": "next",   "data": {"seq": 1, "image": "<base64 JPEG>", "instruction": "前往饮水机旁边停下"}}
```

| 字段 | 含义 |
| --- | --- |
| `login` | 每个连接一次，建立会话 |
| `reset` | 清空服务端帧历史，开新 episode。**只在换指令、重连或失败重试后发**；中途清空会让模型忘掉已经找到的目标 |
| `next` | 把这一帧追加进历史；`instruction` 非空则推理，留空只填历史 |
| `image` | JPEG 或 PNG 的 base64，按相机原生分辨率发，服务端自己 resize |
| 响应 `stop` | 模型判定到达（解码出的路点为全零） |
| 响应 `actions.actions` | 累积路点 `[前向 m, 横向 m, 偏航 rad]`，H=10 |

机器人侧的 `vln_client` 已经实现了这套协议，使用者不需要自己写客户端。

## 7. 把地址填进部署清单

```yaml
skill:
  - name: lightnav_navigation
    url: https://github.com/syswonder/skill-agilex-ranger-lightnav-rbnx
    config:
      server_url: ws://MODEL_HOST:8051
```

两个常见错误：

- **写成 HTTP 地址**：服务只提供 WebSocket，`http://` 会被拒绝；
- **带上路径**（如 `ws://HOST:8051/vln`）：服务只有一个端点，带路径会连接失败。

## 8. 常见问题

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 启动即失败，提示 `server_url` 相关 | 地址为空、协议不对或带了路径 | 改成 `ws://HOST:PORT` |
| 机器人不动，状态显示 `awaiting-instruction` | 正常：`require_instruction` 默认开启，等待指令 | 下发一条指令，不是故障 |
| 机器人不动，状态显示 `blocked` | 深度门控关闭了执行 | 检查前方是否有近障碍，或深度话题是否在发 |
| 连续 3 次请求失败后任务被丢弃 | 服务不可达，技能主动清空计划 | 恢复服务后重新下发指令 |
| 答案间隔明显变慢 | 服务端 GPU 被其它任务占用 | 换卡或降低并发 |
