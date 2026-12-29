# 使用说明：在部署清单里接入 LightNav-0 导航技能

面向需要给 Ranger Mini V3 加上"一句话导航"能力的集成工程师。完成后，Pilot 或操作员可以
用一条自然语言指令让底盘开往目标并停在那里。

<div class="procedure-meta">
  <div><strong>技能仓库</strong><code>syswonder/skill-agilex-ranger-lightnav-rbnx</code></div>
  <div><strong>能力约定</strong><code>robonix/skill/lightnav/task</code>（MCP）</div>
  <div><strong>适用硬件</strong>AgileX Ranger Mini V3 + RGB-D 相机（可选 3D 雷达用于门控）</div>
</div>

## 前置条件

- 已有一个可启动的 Robonix 部署仓库，底盘、相机原语已在清单里配置好；
- 算力主机上已经跑起 `lightnav-serve`，见 [`MODEL_SERVER.md`](MODEL_SERVER.md)；
- 机器人可发送 `/cmd_vel` 并已配置安全急停。

## 在清单中声明技能

```yaml
skill:
  - name: lightnav_navigation
    url: https://github.com/syswonder/skill-agilex-ranger-lightnav-rbnx
    branch: main
    config:
      mode: dry-run
      source_pipeline: true
      rgb_topic: /camera_435i/color/image_raw
      depth_topic: /camera_435i/depth/image_raw
      server_url: ws://MODEL_HOST:8051
      safety_gate_enabled: true
      lidar_guard_enabled: false
```

`rbnx boot` 看到 `url:` 会拉取本仓库并先在包内执行 `build.sh`，再启动 `start.sh`。
`build.sh` 自动完成 Python 环境准备与 ROS 2 接口构建，使用者不需要手工装依赖。

配置项完整说明见 [`../config.spec`](../config.spec)。最关键的四个：

| 字段 | 说明 |
| --- | --- |
| `mode` | `dry-run` 或 `live`。dry-run 不创建速度发布者，先在此档验证链路 |
| `source_pipeline` | 必须为 `true`：运行上游 `vln_client` + `vln_mpc` |
| `server_url` | 远程模型地址，`ws://HOST:PORT`，不带路径 |
| `safety_gate_enabled` | 深度门控开关；开启时 `depth_topic` 必须有效 |

## 启动与验证

```bash
bash start.sh
```

在容器内确认技能已注册：

```bash
rbnx caps -v | grep -A4 lightnav_navigation
```

应看到 `lightnav_navigation [ACTIVE]`，能力列表包含 `robonix/skill/lightnav/task`。

确认能力约定对 Pilot 可见：

```bash
rbnx describe --provider lightnav_navigation
```

## 本体描述与 Pilot

Pilot 通过 Atlas 中实际注册的能力发现技能，不依赖 `soma.yaml` 的 `exports` 创建提供方；
`exports` 用于让本体描述与运行时一致。建议在部署的 `soma.yaml` 里补一条归属记录：

```yaml
robot:
  exports:
    - provider_id: lightnav_navigation
      capabilities:
        - { path: robonix/skill/lightnav/task, description: "Drive to a natural-language goal and stop." }
```

Pilot 看到的技能摘要来自 `CAPABILITY.md` 的 frontmatter：
`Drive an AgileX Ranger Mini V3 toward a natural-language goal with a remote LightNav-0 policy; ...`，
并以 `lightnav_navigation [skill]` 出现在能力文档索引里。首次调用前 Pilot 会读完整
`CAPABILITY.md`，所以指令必须以"到达并停下"为目标结尾，且一次只下发一个任务。

本技能的契约固定为 `robonix/skill/lightnav/task`（MCP，`kind = "skill"`,
`user_invocable = true`），不要在部署清单里改成 primitive 命名空间。

## 下发指令

两种入口等价，任选其一。

**方式一：MCP 能力约定**（Pilot 使用）

```jsonc
{"capability": "robonix/skill/lightnav/task",
 "args": {"operation": "set", "instruction": "前往饮水机旁边停下"}}
```

`set` 会等到任务结束才返回，所以一个计划节点正好对应一次完整导航。

**方式二：ROS 话题**（脚本调试）

```bash
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
scripts/set_vln_instruction.sh "前往饮水机旁边停下"
scripts/set_vln_instruction.sh stop
```

`stop` 是保留字，用于中止当前任务。

## 状态

```bash
ros2 topic echo /ranger/vln/status --once
```

| 状态 | 含义 |
| --- | --- |
| `awaiting-instruction` | 空闲，没有指令，模型不被调用 |
| `running` | 正在执行指令 |
| `finished` | 模型判定到达，任务结束 |
| `stopped` | 被操作员或外部停止 |
| `blocked` | 深度门控关闭了执行，等待前方清空后自动恢复 |

## 安全门控

技能自带三道门控，都独立于模型，不需要额外配置：

- **深度门控**（`safety_gate_enabled`）：前方近于 `safety_gate_stop_m` 时停住并报 `blocked`；
- **雷达门控**（`lidar_guard_enabled`）：按点云斥力压低速度、修正航向，不会绕障；
- **底盘守卫**：始终启用，限速、限加速度、只前进、指令超时归零、转弯半径钳制。

第一轮联调请保持 `mode: dry-run` 并确认状态变化正确，再改 `live` 实车验证。

## 与 Nav2 共用底盘（命令仲裁）

本技能只写自己的请求话题，不直接抢 `/cmd_vel`。要让 Nav2 与本技能共存，需要另一个包
`skill-chassis-arbiter-rbnx` 作为唯一 `/cmd_vel` 写入者：

```yaml
service:
  - name: chassis_arbiter
    url: https://github.com/syswonder/skill-chassis-arbiter-rbnx
    config:
      output_topic: /cmd_vel
      sources:
        nav2: /chassis/request/nav2
        vln: /chassis/request/vln

# Nav2 侧
#   velocity_output_topic: /chassis/request/nav2

# LightNav 技能侧
#   guard_input_topic: /ranger/vln/selected_cmd_vel
#   guard_output_topic: /chassis/request/vln
```

## 停止与清理

```bash
bash stop.sh
```

清理 `vln_client` / `vln_mpc` 两个上游子进程。正常的 `rbnx shutdown` 会先发
Driver(CMD_SHUTDOWN) 让技能归零并收尾，`stop.sh` 只兜底处理异常退出留下的进程。

## 已知限制

- 不具备自主避障或路径规划能力；模型输出的是机体动作，技能不知道自己在哪；
- 不支持倒车，底盘守卫强制前进优先；
- 区域未在 Scene 标注时，技能不会自动搜索目标物体；
- 直接写 `/cmd_vel` 时会与 Nav2 冲突；与 Nav2 共存必须配置 `chassis_arbiter`（见上一节）；
- 模型服务不可达时会自动停车，连续失败达到阈值后清空当前计划。
