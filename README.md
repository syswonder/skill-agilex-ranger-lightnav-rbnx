# skill-agilex-ranger-lightnav-rbnx

Robonix 技能：把一句自然语言指令（如 *"前往饮水机旁边停下"*）变成 Ranger Mini V3 底盘的
运动。技能内部包含远程模型客户端、上游路点 MPC、两道本地安全门控和 Ranger 底盘守卫。

模型本身不在本仓库。它作为 `lightnav-serve` 跑在另一台算力主机上，构建与启动步骤见
[`docs/MODEL_SERVER.md`](docs/MODEL_SERVER.md)。

## 能力约定

| 能力约定 | 传输 | 用途 |
| --- | --- | --- |
| `robonix/lifecycle/driver` | gRPC | 共享生命周期（由 Robonix 提供，无需在本包声明） |
| `robonix/skill/lightnav/task` | MCP | `set` / `get` / `stop` 一条导航指令 |

`set` 会阻塞到任务结束，因此一个计划节点等于一次导航任务：Pilot 在机器人真正走完之前
拿不到"已完成"的结果，不会重复下发同一条指令。

## 命令链

```text
相机 ──▶ vln_client（上游源码）──WS──▶ lightnav-serve（远程算力主机）
                    │
                    ▼
              vln_mpc（上游源码）──▶ vln/cmd_vel (vx, wz)
                    │
                    ▼
         LightNavNode（本包：转发 / 限幅 / 状态 / 看门狗）
                    │
                    ▼
   /ranger/vln/cmd_vel_raw → source mux → chassis guard → /cmd_vel → CAN
```

两个上游 ROS 节点原样保存在 `vendor/` 内并原样运行；`source_pipeline.py` 不含任何模型或
控制算法。`RangerChassisGuardNode` 是 `/cmd_vel` 的唯一写入者。

## 安全门控

技能自带三道本地约束，全部独立于模型：

| 门控 | 行为 | 默认 |
| --- | --- | --- |
| 深度近障碍闸（`safety_gate.py`） | 前方深度带内出现近于阈值的表面即输出零速，任务标记为 `blocked` 并停止向模型发请求 | 包内默认开启，部署清单需显式给出 `safety_gate_enabled` |
| 雷达势场守卫（`lidar_guard.py`） | 按点云逐点斥力矢量修正航向、压低前进速度；**不会**绕障 | 包内默认关闭，部署清单开启 |
| 底盘守卫（`chassis_guard*.py`） | 限速、限加速度、只前进、指令超时归零、转弯半径钳制；Ranger 在转弯半径以下会丢弃 `linear.x`，守卫防止这件事静默发生 | 始终启用（`mode: dry-run` 时整个守卫不启动） |

深度闸是**反射式停车**，不是避障；雷达守卫只减速不改方向。技能不具备自主绕障能力。

## 模块

| 文件 | 作用 |
| --- | --- |
| `source_pipeline.py` | activate 时拉起源码 `vln_client` / `vln_mpc`，deactivate 时终止；指令 sink |
| `core.py` | `RuntimeConfig`：配置解析与校验，非法值直接让初始化失败 |
| `ros_node.py` | ROS 节点：图像订阅/预处理、计划伺服、状态发布、看门狗、指令入口 |
| `vln_runtime.py` | 计划存储、里程计伺服、任务收尾闩锁 |
| `safety_gate.py` | 深度近障碍急停（fail-closed） |
| `lidar_guard.py` | 点云势场：航向修正 + 前进减速 |
| `source_mux.py` | 速度来源互斥（`vln` / `nav`），只放行被选中的那一路 |
| `chassis_guard*.py` | Ranger 限速、加速度、只前进、超时、转弯半径钳制 |

## 在部署清单里使用

```yaml
skill:
  - name: lightnav_navigation
    url: https://github.com/syswonder/skill-agilex-ranger-lightnav-rbnx
    branch: main
    config:
      mode: dry-run              # 先 dry-run：不创建速度发布者，守卫不启动
      source_pipeline: true      # 运行上游 vln_client + vln_mpc
      rgb_topic: /camera_435i/color/image_raw
      depth_topic: /camera_435i/depth/image_raw
      server_url: ws://MODEL_HOST:8051
      safety_gate_enabled: true
      lidar_guard_enabled: true
```

`url:` 指向本仓库后，`rbnx boot` 会自动拉取源码并在启动前执行 `build.sh`，
使用者不需要手工准备 Python 环境。`build.sh` 会：

1. 用 `rbnx codegen --mcp --ros2` 生成生命周期与任务绑定；
2. 构建 Robonix ROS 2 接口 overlay；
3. 检查并按需安装运行时依赖（`cv2`、`cv_bridge`、`rclpy`、`casadi`、`aiohttp`）。

`server_url` 没有默认值可用，必须先按 [`docs/MODEL_SERVER.md`](docs/MODEL_SERVER.md)
把模型服务跑起来。地址缺失或格式不对时启动会直接失败，不会带着空地址空转。

## 与 Nav2 共存

本技能默认把速度发到 `/ranger/vln/selected_cmd_vel → /chassis/request/vln`（由
`guard_output_topic` 配置）。与 Nav2 共用底盘时，需要另一个包
`skill-chassis-arbiter-rbnx` 作为唯一 `/cmd_vel` 写入者，并在其 manifest 的
`sources` 中登记 `nav2` 与 `vln` 两个命令源；详见 `docs/USAGE.md`。

## 指令入口

两条等价入口：

- MCP：`robonix/skill/lightnav/task`，`{"operation": "set", "instruction": "..."}`
- ROS 话题：`scripts/set_vln_instruction.sh "前往饮水机旁边停下"`

`stop` 是保留字，退掉当前计划而不是变成目标。dry-run 下状态照常更新，但不下发速度。

## 测试

```bash
python3 -m unittest discover -s tests -q
```

离线测试不需要 ROS、相机、CAN 或模型服务（WebSocket 用假 transport）。
