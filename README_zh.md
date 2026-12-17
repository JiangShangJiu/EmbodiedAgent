# EmbodiedAgent：双臂自主技能生成与任务运动规划系统

[English](README.md) | 中文

EmbodiedAgent 是一个面向**双臂桌面操作**的具身智能系统，运行在 MuJoCo 中的 **2 × Franka Panda** 平台上。

核心目标：机器人初始技能库只有**单臂抓放（`Pick` / `Place`）**，遇到必须双臂协作的新任务（例如端起一个宽双把手托盘）时，系统能**自己诊断出“缺技能”**，让大语言模型用结构化 DSL **写出新的双臂技能**，经过**多级仿真验证**后注册进规划器，并在全新扰动场景中**直接复用**。

![系统架构](artifacts/figures/fig1_architecture.png)

---

## 目录

- [1. 解决什么问题](#1-解决什么问题)
- [2. 系统架构](#2-系统架构)
- [3. 关键设计](#3-关键设计)
- [4. 任务场景](#4-任务场景)
- [5. 实验结果](#5-实验结果)
- [6. 演示视频与图表](#6-演示视频与图表)
- [7. 快速开始](#7-快速开始)
- [8. 目录结构](#8-目录结构)
- [9. 仿真假设与局限](#9-仿真假设与局限)

---

## 1. 解决什么问题

| 问题 | 本系统的做法 |
| --- | --- |
| 规划失败时，是“缺技能”还是“没采样到/超时”？ | 独立可达性诊断器 + 确定性失败分类规则，只有证明“当前域内符号不可达”才允许生成新技能 |
| 大模型直接写控制代码不安全、不可验证 | 大模型只输出受 Schema 约束的 **DSL v2**，不输出关节指令或任意 Python |
| 生成的技能“看起来对”，物理上不一定可行 | **L0–L3 五级验证漏斗**：静态 → 几何 → 隔离物理仿真 → 语义效果 → 统计分布（SPRT） |
| 双臂协作（共持、内力、相对位姿）难以自动化 | 协调控制层固定提供相对雅可比、内力调节、相对位姿保持；技能只负责组合与参数化 |
| 评测容易“自己考自己” | 留出集与消融集 SHA256 封印、访问日志、`bwrap` 文件系统隔离 Oracle 与留出数据 |

---

## 2. 系统架构

整体是一个“**规划 → 诊断 → 生成 → 验证 → 注册 → 重规划**”的闭环：

```mermaid
flowchart LR
    W["世界状态<br/>arm 索引谓词"] --> P["PDDLStream TAMP"]
    P -->|计划| C["500 Hz 协调控制<br/>+ 安全监控"]
    C --> O["物理执行结果"]
    P -->|符号不可达 + proof_chain| D["确定性诊断器"]
    D -->|skill_gap| G["技能提议器<br/>输出 DSL v2"]
    G --> V["L0–L3 验证漏斗"]
    V -->|逐级诊断反馈 ≤5 轮| G
    V -->|全部通过| R["版本化技能注册表"]
    R -->|新 PDDL 算子 + 采样流| P
```

| 模块 | 职责 | 代码位置 |
| --- | --- | --- |
| World Model | 双臂几何/符号状态、arm 索引谓词（`HandEmpty(arm)`、`Holding(arm,o,g)`、`CoHolding`） | `src/embodied_agent/world_model/` |
| TAMP Planner | 臂索引 PDDL 域、双臂/闭链 IK、双臂运动流、有限预算 PDDLStream、可达性诊断 | `src/embodied_agent/planning/` |
| Coordination Control | 力矩阻抗、相对雅可比、内力估计与前馈、HQP-lite QP | `src/embodied_agent/control/` |
| Executor & Primitives | 15 个原语（`Cohold`、`BimanualMove`、`MaintainConstraint` 等）与动作边界监控 | `src/embodied_agent/execution/` |
| Safety Monitor | 关节/速度/力/臂间距离/抓持滑移监控与协调停机状态机 | `src/embodied_agent/safety/` |
| Skill Manager | DSL v2 Schema、安全加载、编译器、版本化注册表 | `src/embodied_agent/skills/` |
| Validator | L1 几何、L2 隔离物理、L2.5 语义、L3 分布 + 统计检验 | `src/embodied_agent/validation/` |
| Agent | 8 个工具、确定性诊断、提示词、有界工具调用循环 | `src/embodied_agent/agent/` |

---

## 3. 关键设计

### 3.1 DSL v2：一份描述，四种产物

一个技能用 YAML/JSON 描述，编译器同时生成：

1. **PDDL 算子**（类型化参数、arm 索引、前置条件、增删效果）
2. **PDDLStream 采样流**（domain facts、输入输出、认证事实、采样器参数）
3. **执行程序**（原语序列、两臂角色、同步、阻抗、内力带）
4. **验证规则**（允许接触、力上限、同步容差、效果检查）

技能参数只能比全局限值更严，不能更宽（全局力上限 50 N、托盘 45 N、自由空间末端速度 0.25 m/s、接触速度 0.10 m/s）。

### 3.2 L0–L3 验证漏斗

| 级别 | 检查内容 |
| --- | --- |
| L0 | Schema、类型、谓词、arm 绑定、同步声明、`load_share` 之和为 1、限值不越界、目标连通性 |
| L1 | 双臂 IK、闭链 IK、臂-臂碰撞、路径碰撞、物体扫掠碰撞 |
| L2 | 在**隔离的** MuJoCo 环境中执行，检查力、内力、相对位姿、倾角、滑移、禁止接触；主场景 `state_hash` 不变 |
| L2.5 | 增删效果与观测一致性（precision/recall）、逐前提 near-miss 负测试 |
| L3 | feedback 10 场景 + confirmation SPRT（H0=0.80 / H1=0.90，α=0.05，β=0.20，最多 100） |

### 3.3 防泄漏与可复现

- 留出集（100 场景）与独立消融集（60 场景）均 SHA256 封印，每次读取留出集写入 `benchmarks/holdout/ACCESS_LOG.md`
- 技能生成阶段用 `bwrap --tmpfs` 在挂载命名空间中隐藏 `benchmarks/oracle_skills/` 与 `benchmarks/holdout/`
- 复现包 `artifacts/repro_bundle/` 记录版本、commit、配置/数据 SHA256、随机种子、提示词与工具 Schema 哈希、日志 Schema

### 3.4 机器人 Harness 层

- `RobotObservation` / `PrimitiveExecutor` / `RobotHarness` 协议，MuJoCo 为首个后端；`AgentTools` 不再内联构造执行器。
- 每次 `execute_plan` 生成 `ExecutionReceipt`（ALLOW / MODIFY / BLOCK / REQUIRE_HUMAN_CONFIRMATION），含 `state_id`、`safety_status`、deadline 与停止原因，写入 `<run>/audit/receipts.jsonl`。
- 可选视觉：`--enable-vision` 注册 `observe_scene` / `project_point`，提供固定自由相机 RGB（PPM）、几何投影与 `mj_ray` 反投影。
- ROSClaw 南向为契约适配层（`request_guarded_action`），未做真机验证；缺 dual-Panda body，且 MuJoCo 版本与主仓库冲突，需要独立进程/venv。

---

## 4. 任务场景

| 任务 | 描述 | 为什么必须双臂 |
| --- | --- | --- |
| **T1（主任务）** | 双把手托盘共持搬运并放入目标区，最后双臂释放 | 把手间距约 0.28 m，单手抓一侧产生大力矩，倾角超过 5°；单臂基线全部失败 |
| **T2（扩展）** | 一臂扶持悬空带槽容器，另一臂把销钉插入槽中 | 需要 `MaintainConstraint` 在插入侧向力下保持相对位姿 |
| **M2 回归** | 单臂推动不可抓取的圆盘进入目标区 | 单臂子技能回归测试 |

验证分布包含：质量 ±20%、摩擦 ±30%、位姿噪声 5 mm、镜像布局、控制延迟。

---

## 5. 实验结果

### 5.1 自主技能生成（M6）

| 指标 | 结果 |
| --- | --- |
| 独立运行（新进程 + 空双臂库 + 新上下文） | **30/30 注册且执行成功** |
| 平均候选修订次数 | 3.8（预算 5） |
| Token 消耗 | 7,307,340 prompt + 243,125 completion |
| 总成本 / 墙钟 | ¥1.80 / 4,932 s |
| 验证前后主场景 `state_hash` | 30/30 不变 |
| 失败诊断混淆矩阵（42 例 / 9 类） | 准确率 1.00，Macro-F1 1.00 |

### 5.2 留出集复用（M7，100 场景，关闭生成）

| 条件 | 任务成功 | 双臂释放 | Wilson 95% CI | 安全停机 |
| --- | --- | --- | --- | --- |
| 生成技能（含 Release） | **92/100** | 92/100 | [0.850, 0.959] | 4 |
| 人工 Oracle | **92/100** | 92/100 | [0.850, 0.959] | 4 |
| 生成技能（仅共持，无 Release） | 91/100 | 0/100 | [0.838, 0.952] | 4 |
| 无协调（关闭内力与相对位姿耦合） | **0/100** | 0/100 | [0.000, 0.037] | 97 |
| 单臂 | **0/100** | 0/100 | [0.000, 0.037] | 50 |

- 生成技能 vs 无协调 / 单臂：配对 McNemar，Holm 校正 p = 2.83e-27
- 生成技能 vs Oracle：b = 0，c = 0，p = 1.0（无差异）
- 无协调失败来自真实抓持滑移：平均滑移 4.25 mm、最大 5.36 mm，平均内力 9.40 N（协调条件为 31.20 N）

![留出集与遥测](artifacts/figures/fig3_holdout_and_telemetry.png)

### 5.3 消融实验（独立封印消融集，n = 60）

| 条件 | 成功 | Holm 校正 p（vs 完整系统） |
| --- | --- | --- |
| 完整系统 | **56/60** | — |
| 人工 Oracle | 56/60 | 1.00 |
| LLM DSL 不经 TAMP | 58/60 | 1.00 |
| 无 `MaintainConstraint`（T1 直线搬运） | 52/60 | 0.375 |
| 无 L3 分布验证 | **31/60** | 1.67e-06 |
| 独立双臂（主对比） | **0/60** | 2.78e-17 |
| 无内力调节 | 0/60 | 3.05e-16 |
| 顺序双臂 | 0/60 | 3.05e-16 |
| 单臂 | 0/60 | 3.05e-16 |
| 无技能持久化 | 0/60 | 3.05e-16 |
| 仅检索（禁用生成） | 0/60 | 3.05e-16 |
| Code-as-Policies | 0/60 | 3.05e-16 |
| 仅共持（严格释放判据） | 0/60 | 3.05e-16 |

补充对照：

- **T2 `MaintainConstraint`（n = 20）**：开启 17/20，关闭 0/20，McNemar p = 1.53e-05
- **随机/网格 DSL 搜索**：预算 5 和 25 次均未找到通过全部验证的技能

![消融矩阵](artifacts/figures/fig2_ablation_matrix.png)

---

## 6. 演示视频与图表

| 视频 | 内容 |
| --- | --- |
| [`showcase_m1_m7.mp4`](artifacts/showcase_m1_m7.mp4) | 合集：M2 单臂推 + T1 生成技能 + T1 无协调失败 + T1 单臂失败 + T2 插接 |
| [`t1_m6_generated_release.mp4`](artifacts/t1_m6_generated_release.mp4) | 生成技能 `bimanual_tray_carry v0.1.2` 真实执行，实时显示滑移与内力 |
| [`t1_no_coordination_failure.mp4`](artifacts/t1_no_coordination_failure.mp4) | 无协调对照：滑移超过 5 mm 触发安全停机 |
| [`m2_single_arm_push.mp4`](artifacts/m2_single_arm_push.mp4) | 单臂推不可抓取圆盘进入目标区 |
| [`t1_single_arm_failure.mp4`](artifacts/t1_single_arm_failure.mp4) | 单臂基线：托盘无法离开桌面 |
| [`t2_hold_and_insert.mp4`](artifacts/t2_hold_and_insert.mp4) | 一臂扶持、一臂插入 |

### 移动双臂统一 TAMP 扩展演示（新增）

在统一全向移动双臂平台（AGV + 2 × Franka Panda，17-DOF 全身动力学）与单一 PDDLStream TAMP 框架上新增两大工业场景，详见 [`docs/MOBILE_DUAL_ARM_GUIDE.md`](docs/MOBILE_DUAL_ARM_GUIDE.md)：

| 视频 / 图表 | 内容 |
| --- | --- |
| [`mobile_dual_arm_showcase.mp4`](artifacts/mobile_dual_arm/mobile_dual_arm_showcase.mp4) | **主展示合集**：统一三层解耦架构 + 场景一协同搬运 + 场景二动态流水线全流程 |
| [`scenario1_cooperative_transport.mp4`](artifacts/mobile_dual_arm/scenario1_cooperative_transport.mp4) | **场景一（协同搬运）**：阻塞料箱自主清理 + 单/双臂模式决策 + SE(2) 避障与 17-DOF 闭链搬运（倾角 1.57°、相对误差 4.18 mm） |
| [`scenario1_reconfig_plan.mp4`](artifacts/mobile_dual_arm/scenario1_reconfig_plan.mp4) | **目标变更自治对照**：修改目标后同一 TAMP 自动生成全新 8 步计划（验证无硬编码） |
| [`scenario2_dynamic_conveyor.mp4`](artifacts/mobile_dual_arm/scenario2_dynamic_conveyor.mp4) | **场景二（动态流水线）**：静止双臂交替动态抓取 + 并行放置 + 工位转运；提速异常触发在线重规划切换移动底盘追捕抓取与回放 |
| [`planning_and_telemetry_summary.png`](artifacts/mobile_dual_arm/planning_and_telemetry_summary.png) | 避障轨迹、料箱姿态/闭链误差、动态追捕时空图与 TAMP/QP 延迟 4 联定量图 |

图表（PNG 300 DPI + SVG）位于 [`artifacts/figures/`](artifacts/figures/)：

| 文件 | 内容 |
| --- | --- |
| `fig1_architecture` | 系统架构与验证闭环 |
| `fig2_ablation_matrix` | 13 条件消融 + T2 对照 + 随机搜索对比 |
| `fig3_holdout_and_telemetry` | 留出集成功率、滑移与内力分布 |
| `fig4_m6_diagnosis_and_batch` | 诊断混淆矩阵与 30 次独立生成批 |
| `fig5_video_keyframes` | 仿真关键帧总览 |

![仿真关键帧](artifacts/figures/fig5_video_keyframes.png)

---

## 7. 快速开始

### 环境

- Python 3.11、MuJoCo 3.4.0、NumPy、SciPy、Pydantic、PyYAML、pytest
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) Panda 模型（路径在 `configs/platform_dual_panda.yaml` 中配置）
- `third_party/pddlstream`（含编译好的 Fast Downward），见 [`third_party/README.md`](third_party/README.md)
- 可选：`bubblewrap`（Oracle 隔离）、`ffmpeg`（视频渲染）

### 常用命令

```bash
# 安装与测试（124 个测试）
python3 -m pip install -e ".[dev]"
export MUJOCO_MENAGERIE=/path/to/mujoco_menagerie  # 可选；默认 ~/mujoco/mujoco_menagerie
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 scripts/smoke_m1.py

# 校验封印数据集
PYTHONPATH=src python3 scripts/seal_holdout.py --verify
PYTHONPATH=src python3 scripts/seal_ablation.py --verify

# Oracle 验收与单臂基线
PYTHONPATH=src python3 scripts/eval_m5.py --n-feedback 10 --n-confirmation 100 --use-sprt
PYTHONPATH=src python3 scripts/eval_m5_single_arm.py --n 50

# 技能生成闭环（无需 API 的离线冒烟）
PYTHONPATH=src python3 scripts/run_m6.py --mock
# 真实生成（需环境变量 DEEPSEEK_API_KEY）
PYTHONPATH=src python3 scripts/run_m6.py --runs 1
PYTHONPATH=src python3 scripts/run_m6_batch.py --runs 30 --parallel 4

# 诊断评测、消融矩阵、复现包
PYTHONPATH=src python3 scripts/eval_diagnosis.py
PYTHONPATH=src python3 scripts/eval_ablations.py --workers 4
PYTHONPATH=src python3 scripts/make_repro_bundle.py

# 留出集评测（每个条件需显式确认）
PYTHONPATH=src python3 scripts/eval_m7.py --condition generated --confirm-holdout

# 渲染视频与绘制图表
PYTHONPATH=src python3 scripts/render_demo.py --mode new-showcase
PYTHONPATH=src python3 scripts/make_figures.py
```

> 内存较小的机器上建议 `--workers 4` 以内。

---

## 8. 目录结构

```text
EmbodiedAgent/
├── src/embodied_agent/
│   ├── environment/      # 双 Panda 场景、力矩执行器、快照与重放
│   ├── world_model/      # arm 索引谓词
│   ├── planning/         # PDDL 域、可达性诊断、PDDLStream、双臂 IK/运动
│   ├── control/          # 阻抗、相对雅可比、内力、QP
│   ├── execution/        # 原语与执行器
│   ├── safety/           # 安全监控与协调停机
│   ├── skills/           # DSL v2、加载器、编译器、注册表、采样器
│   ├── validation/       # L1/L2/L2.5/L3、统计、T2、消融基线、推回归
│   ├── agent/            # 工具、诊断、提示词、调用循环
│   └── isolation.py      # bwrap 隔离与路径守卫
├── configs/              # 平台、场景、全局限值
├── skills/base/          # 初始单臂 pick/place
├── benchmarks/
│   ├── oracle_skills/    # 人工 Oracle 技能
│   ├── holdout/          # 封印留出集 + 访问日志
│   ├── ablation/         # 封印消融集
│   └── diagnosis_corpus.jsonl
├── scripts/              # 评测、生成、渲染、绘图、复现包
├── tests/                # 124 个测试
├── artifacts/            # 结果 JSON、视频、图表、复现包
├── docs/
│   ├── EVALUATION.md     # 预注册评测协议与全部结果
│   └── ANALYSIS_PLAN.md  # 消融分析计划
└── TASKS.md              # 系统设计说明与里程碑清单
```

---

## 9. 仿真假设与局限

- **全状态可观测**：使用 MuJoCo 真值，不含视觉感知；所有成功率是感知理想化上界。
- **夹爪力代理**：Menagerie Panda 夹爪约 1.25 N/指，远低于真实 Franka Hand（30–70 N），因此 T1 使用 **0.5 kg 托盘代理**（真实设计 4.5 kg）；T2 使用 80 g 容器、90 mm 销钉，并仅在 T2 配置中将夹爪力放大 8 倍。上真机需重新标定夹爪力与摩擦。
- **规划语义**：v1 只支持原子双臂 macro-action，不声称支持双臂独立并行调度。
- **流程偏差**：留出集在 M4 代码完成后生成并封印（manifest 已记录）；修复滑移遥测与无协调控制律后进行过一次验证复用，均记录在访问日志中。
- **未实现**：真机、VLA/RL、完整动态 HQP。视觉为可选（`--enable-vision`）的固定相机 RGB + 几何投影/射线反投影通道，不是学习式感知栈。

详细协议与统计见 [`docs/EVALUATION.md`](docs/EVALUATION.md)，设计细节与里程碑见 [`TASKS.md`](TASKS.md)。
