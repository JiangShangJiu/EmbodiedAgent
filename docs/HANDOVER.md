# HANDOVER — EmbodiedAgent 双臂项目

**交接日期**：2026-11-29（M2–M5 更新）
**当前里程碑**：M1–M5 完成并有验收数据；M6 **30/30 完整门槛独立 run 注册并执行成功**；M7 封印 holdout 主结果/ Oracle/单臂/无协调四条件已完成（生成技能 91/100，Oracle 92/100）；剩余为完整消融矩阵/复现包；T1/T2 展示视频已生成。
**仓库**：`/home/xiaomeng/code/EmbodiedAgent`（本地 git 仓库）
**原稿**：[`TASKS.v1.single-arm.md`](../TASKS.v1.single-arm.md)；修订版：[`TASKS.md`](../TASKS.md)
**新增文档**：[`M2_M5_IMPLEMENTATION.md`](M2_M5_IMPLEMENTATION.md)、[`M6_IMPLEMENTATION.md`](M6_IMPLEMENTATION.md)、[`EVALUATION.md`](EVALUATION.md)

---

## 0. 给接手人的 TL;DR

1. **先读** [`TASKS.md`](../TASKS.md) 的 §0（修订对照）、§1.2（范围/假设）、§3.2–§3.6（状态/DSL/TAMP/控制/安全）、§9.2–§9.3（M1–M7 与评测），以及 [`M2_M5_IMPLEMENTATION.md`](M2_M5_IMPLEMENTATION.md)（M2–M5 实现映射/偏差）和 [`EVALUATION.md`](EVALUATION.md)（预注册评测协议）。`docs/reviews/` 只是审阅背景，2026 文献引用需逐篇复核。
2. **M1–M5 已完成到“代码 + 功能测试 + M5 验收”层**：双 Panda 场景/快照/谓词；臂索引 PDDL 域 + reachability 诊断 + finite-budget PDDLStream；力矩阻抗/相对雅可比/内力/QP + 15 原语 + 协调停机；DSL v2 编译/注册；L0–L2.5 + L3 feedback/confirmation；Oracle 技能；T2 持握+插孔。**M5 结果**：feedback 10/10（Wilson [0.722,1.000]），confirmation 24/24（Wilson [0.862,1.000]，SPRT 接受 H1，0 安全停机），单臂基线 0/50。**没有** M6 LLM 生成闭环、M7 holdout 统计跑批、视觉/真机/RL。
3. **M6/M7 主结果已完成，剩余消融与复现包**：M6 30 次独立进程、完整 L0–L3 confirmation 批量 **30/30 注册并执行成功**（平均 3.8 次修订，¥1.80，82 分钟，全部 state_hash 不变）。M7 封印 holdout 100 场景：生成 `bimanual_tray_carry` **91/100**（Wilson [0.838,0.952]）、Oracle **92/100**、单臂 **0/100**、无协调 **0/100**（McNemar p≈8.1e-28）。剩余：诊断混淆矩阵、M7 完整消融矩阵（顺序 vs 联合、无 L3、无持久化、检索/随机 DSL、LLM-DSL-无-TAMP、Code-as-Policies）、复现包。
4. **视频**：[`artifacts/showcase_dual_arm.mp4`](../artifacts/showcase_dual_arm.mp4)（标题 + T1 成功 + T1 单臂失败 + T2 插孔）；单段视频 `t1_bimanual_carry_success.mp4`、`t1_single_arm_failure.mp4`、`t2_hold_and_insert.mp4`。生成命令：`MUJOCO_GL=glfw PYTHONPATH=src python3 scripts/render_demo.py --mode all`。
5. **git**：EmbodiedAgent 已建立本地仓库并提交本轮 M2–M5 工作。原单臂文档已备份为 `TASKS.v1.single-arm.md`。
6. **流程偏差**：holdout 在 M4 代码完成后（2026-11-29）才生成并 SHA256 封印，manifest 已记录；M6 不得读取，M7 只读一次。

---

## 1. 已经确定的范围决策（不要重新发明）

| 决策 | 内容 | 依据 |
| --- | --- | --- |
| 双臂路线 | **B-lite**：M1 起双臂；单臂 `Pick/Place` 与单臂推 Oracle 保留为子技能、回归、反事实基线 | `docs/reviews/dual_arm_review.md`；`TASKS.md` §0/§9.4 |
| 平台 | **2×Franka Panda**（Menagerie），14 力矩执行器 + 2 夹爪；FR3/FR3 Duo 为平台 spike 的升级路径 | `TASKS.md` §6/§9.4；代码默认 2×Panda |
| 主任务 | **T1 双把手托盘共持搬运**；T2 一臂扶持一臂插入为扩展；圆盘推降为单臂回归 | `TASKS.md` §9.1 |
| 规划语义 | v1 只用**原子双臂 macro-action**（`Cohold`/`CoupledMove`/`Handover`），不声称独立并行；v2 才做 temporal/ScheduleStream | `TASKS.md` §3.4 |
| 观测 | 全状态可观测（MuJoCo ground truth）；不做视觉/状态估计 | `TASKS.md` §1.2 |
| 仿真质量 | 托盘用 **0.5 kg 仿真代理**（真实 4.5 kg）；Menagerie 夹爪约 1.25 N/指，4.5 kg 仿真拿不住 | `configs/platform_dual_panda.yaml`；`TASKS.md` §9.1 注 |
| 安全 | 首版纯仿真；MuJoCo 不是安全 rated；真机需 ISO 12100/10218/TS 15066 | `TASKS.md` §3.6 |

**不要做的事**：

- 不要把第二条手臂加进域里却不加 arm 索引（`HandEmpty(arm)`、`Holding(arm,o,g)`、`CoHolding` 等）。
- 不要在 v1 声称支持双臂独立并行；当前 PDDLStream 计划是顺序 macro-action。
- 不要用 `mjSTATE_PHYSICS` 做接触丰富场景的快照；会丢 `qacc_warmstart`/`ctrl`。
- 不要把 MuJoCo geom friction 的 `max` 规则当成“设置生效”；0.4 会被桌面默认 1.0 掩盖，必须用 `<pair>` 或双方同值。
- 不要把 `AtPose(o, p)` 写成 YAML flow scalar `[AtPose(o, p2)]`；DSL v2 用结构化对象。
- 不要在 M7 holdout 上反复调参；holdout 必须在 M4 前生成并 SHA256 封印。

---

## 2. 仓库地图

> M2–M5 已填充 `planning/`、`control/`、`validation/`、`execution/` 与
> `benchmarks/holdout/`；`agent/` 已实现 M6 工具/诊断/prompts/LLM loop。完整模块映射见
> [`M2_M5_IMPLEMENTATION.md`](M2_M5_IMPLEMENTATION.md) 与
> [`M6_IMPLEMENTATION.md`](M6_IMPLEMENTATION.md)。下图为 M1 时期的原始地图。

```text
EmbodiedAgent/
├── TASKS.md                         # 修订版双臂 B-lite 任务书（权威）
├── TASKS.v1.single-arm.md           # 原单臂稿（备份）
├── README.md                        # 快速上手
├── pyproject.toml                   # Python 3.11, mujoco 3.4.0, pydantic, pytest
├── configs/
│   ├── global_limits.yaml           # 关节/速度/力/工作空间/夹爪/控制限值
│   ├── platform_dual_panda.yaml     # 2×Panda、桌面、托盘/方块/圆盘
│   └── scene_t1_tray.yaml           # T1 目标区、成功判据、分布参数
├── src/embodied_agent/
│   ├── config.py                    # GlobalLimits/SceneConfig
│   ├── environment/
│   │   ├── dual_panda.py            # 场景构建、力矩执行器、接触 pair、env
│   │   └── state.py                 # mjSTATE_INTEGRATION 快照/恢复/哈希
│   ├── world_model/predicates.py    # arm 索引谓词 + kind 分类 + checkers
│   ├── skills/
│   │   ├── schema.py                # DSL v2 Pydantic/JSON Schema
│   │   ├── loader.py                # 安全 YAML（重复键/alias/NaN/大小/深度）
│   │   ├── compiler.py              # L0 静态检查 + PDDL action scaffold
│   │   ├── registry.py              # candidate→validated→registered
│   │   └── samplers.py              # 采样器目录（schema only）
│   ├── safety/monitor.py            # M1 安全监控子集
│   ├── planning/                    # 空目录：M2 在这里做
│   ├── control/                     # 空目录：M3 在这里做
│   ├── validation/                  # 空目录：M4/M5 在这里做
│   ├── execution/                   # 空目录：M3/M4 在这里做
│   └── agent/                       # 空目录：M6 在这里做
├── tests/                           # 40 个测试，全部通过
│   └── fixtures/skills/bimanual_carry.yaml
├── scripts/
│   ├── smoke_m1.py                  # 一键 M1 检查
│   └── render_video.py              # MuJoCo 渲染 + ffmpeg 编码
├── artifacts/
│   └── m1_dual_panda.mp4            # 已生成的 M1 管线视频
├── docs/
│   ├── M1_IMPLEMENTATION.md         # M1 逐项对照与偏差
│   ├── HANDOVER.md                  # 本文件
│   └── reviews/
│       ├── single_arm_review.md     # 单臂审阅报告（背景，2026 引用需复核）
│       └── dual_arm_review.md       # 双臂审阅报告（背景）
└── .gitignore
```

---

## 3. 怎么跑

环境：Python 3.11.7、MuJoCo 3.4.0、Menagerie 在
`/home/xiaomeng/mujoco/mujoco_menagerie/franka_emika_panda/panda.xml`。
若路径不同，改 `configs/platform_dual_panda.yaml` 的 `panda_xml`。

```bash
cd /home/xiaomeng/code/EmbodiedAgent

# 1) 测试（不依赖 pip install；pytest 配置了 pythonpath=src）
PYTHONPATH=src python3 -m pytest -q          # 40 passed
PYTHONPATH=src python3 scripts/smoke_m1.py   # PASS

# 2) 渲染 M1 视频
MUJOCO_GL=glfw PYTHONPATH=src python3 scripts/render_video.py \
  --out artifacts/m1_dual_panda.mp4 --frames 120 --fps 20

# 3) 可选：可编辑安装
python3 -m pip install -e ".[dev]"
```

**渲染环境注意**：

- 本机 `MUJOCO_GL=egl` 和 `osmesa` 都失败；`MUJOCO_GL=glfw` 可用。
- 无显示器的机器用：`xvfb-run -a env MUJOCO_GL=glfw python3 scripts/render_video.py ...`。
- 系统有 `/usr/bin/ffmpeg`（4.4.2）；Python 的 `imageio_ffmpeg` 没装，所以脚本用 `subprocess` 调 ffmpeg。
- 视频默认侧视 `azimuth≈90°`；正视（`azimuth≈0°`）两臂会重叠，不要用于最终演示。

---

## 4. M1 已实现清单（对照 `TASKS.md` M1）

| M1 条目 | 实现 | 测试 |
| --- | --- | --- |
| 2×Panda + 桌 + 托盘/方块/圆盘；14 力矩 + 2 夹爪 | `environment/dual_panda.py: build_scene_spec` | `test_dual_panda.py::test_dimensions_and_reset` |
| 力矩执行器逐字段改造 87/87/87/87/12/12/12 | `_convert_arm_actuators_to_torque` | `test_torque_actuator_conversion` |
| 无初始自碰撞 | `DualPandaEnv.reset` + `ready` home pose | `test_dimensions_and_reset`（ncon=0） |
| `mjSTATE_INTEGRATION` + ctrl + model arrays；恢复后 `mj_forward`；版本/mask/size 校验 | `environment/state.py` | `test_snapshot.py`（含 100 步逐位回放） |
| arm 索引谓词 | `world_model/predicates.py` | `test_predicates.py` |
| `Graspable(box)=true`、`Graspable(disk)=false`、`BimanualGraspable(tray)=true` | `WorldModel.graspable/bimanual_graspable` | `test_graspable_geometry`、`test_bimanual_graspable_tray` |
| 接触参数读回：tray-table pair 0.4、finger/tray 0.8、condim 4 | `_configure_contacts` | `test_explicit_contact_parameters` |
| M1 安全监控子集 | `safety/monitor.py` | `test_safety.py` |
| DSL v2 + 安全加载 + L0 编译 | `skills/schema.py`、`loader.py`、`compiler.py`、`samplers.py` | `test_skill_schema.py` |
| 注册表状态机 | `skills/registry.py` | `test_registry.py` |

**当前测试结果**：M1–M5 为 `70 passed`；加入 M6 的 diagnosis/tools/loop 测试后共
`82 passed`（最终回归命令见 README）。M2–M5 的新模块见
[`M2_M5_IMPLEMENTATION.md`](M2_M5_IMPLEMENTATION.md)，M6 见
[`M6_IMPLEMENTATION.md`](M6_IMPLEMENTATION.md)。

**M1 的已知偏差（不要当成已完成）**：

- `Holding` 运行时只查“双指接触 + 夹爪宽度”，2 cm lift 只作为 L2/L2.5 验证，不做每步移动机器人的 checker。
- `CoHolding` 目前只查双臂持握 + 相对位姿；**内力估计/负载分配还没实现**（M3）。
- 接触参数只给 tray-table 建了 `<pair>`；box/disk 的 table 接触仍走 MuJoCo geom max 规则，后续补 pair。
- 托盘是 **0.5 kg 仿真代理**（真实 4.5 kg）；单臂 mask 实验还没跑，T1 的“必须双臂”尚未被实验证明。
- home/stow EE z≈1.37 m，`global_limits.yaml` 的 `z_max=1.45` 是包含 stow 的监控范围；任务区仍是 0.72–1.20 m。
- `Graspable` 是保守的几何充分条件，不证明物理上不可抓；圆盘 false 是形状/尺寸共同导致。

---

## 5. M6–M7 任务分解（M2–M5 已完成）

> M2–M5 的实现、测试与偏差见 [`M2_M5_IMPLEMENTATION.md`](M2_M5_IMPLEMENTATION.md)；以下 M2–M5 小节保留为原始计划，供追溯。依赖顺序：M2 → M3 → M4 → M5 → M6 → M7。

### M2 · 双臂 TAMP 基线与单臂反事实（已完成，见 M2_M5_IMPLEMENTATION.md）

**目标**：让 `symbolic_unreachable` 真正可产生，建立臂索引 PDDL 域，接 PDDLStream，完成“单臂失败、双臂脚本成功”的 T1 基线。

**要建的文件**：

| 文件 | 内容 |
| --- | --- |
| `src/embodied_agent/planning/symbolic/domain.py` | 臂索引 PDDL 域/问题生成：类型（`arm/object/pose/grasp/conf/relpose/traj/region`），动作 `Pick(arm,o,g)`、`Place(arm,o,p)`、`Cohold(o,a1,a2,g1,g2,rel)`、`CoupledMove(o,a1,a2,p1,p2,rel)`、`ReleaseOne/ReleaseBoth`、`Handover`；初始事实注入 |
| `src/embodied_agent/planning/symbolic/reachability.py` | 静态事实闭包 + 反向可达 + `proof_chain`；解析 FD exit 11/12/23；输出 `symbolic_unreachable/unsatisfied/proof_chain`；结论限定“当前域内无解” |
| `src/embodied_agent/planning/tamp/pddlstream_bridge.py` | `pddlstream` 的有限 `max_time`/`max_complexity`；stream 实例 instrumentation（attempts/last_error）；失败证据 |
| `src/embodied_agent/planning/motion/dual_arm_ik.py` | 双臂 IK 采样桩：输入 `arm,o,g`，输出 `q`；先数值 IK（MuJoCo Jacobian/随机重启），后接 PDDLStream |
| `src/embodied_agent/planning/motion/closed_chain_ik.py` | 闭链 IK：`q_left,q_right` 同时满足 `T_rel`；先小范围采样 |
| `src/embodied_agent/planning/motion/dual_arm_motion.py` | 联合/leader-follower 轨迹；traj-traj 碰撞；同步时间参数化 |
| `tests/test_reachability.py` | 圆盘 gap：`goal InRegion(disk, zone)` + 初始 `Graspable(disk)=false` → `symbolic_unreachable`，`unsatisfied` 含 `Graspable(disk)`，`proof_chain` 非空 |
| `tests/test_pddl_domain.py` | 方块目标有解；动作可读出 arm/role；`Cohold` 需要两臂 `HandEmpty` |
| `tests/test_counterfactual.py` | 单臂 mask 的 T1 反事实失败；双臂脚本成功（先用脚本关节轨迹，不要求 TAMP） |

**验收**：

- [ ] 圆盘任务返回 `symbolic_unreachable`，`unsatisfied` 含 `Graspable(disk)`，`proof_chain` 可读；不是“planner 无解但没解释”。
- [ ] 方块任务在臂索引域中找到计划；每条动作有 arm/role。
- [ ] 单臂反事实基线（mask 第二臂）在 T1 失败；双臂脚本成功。
- [ ] PDDLStream 的 stream 实例记录 attempts/last_error；有限预算，不挂死。

**依赖/注意**：

- 当前环境 **没有安装** `pddlstream`/`fast_downward`。安装方式建议：
  ```bash
  git clone https://github.com/caelan/pddlstream.git third_party/pddlstream
  cd third_party/pddlstream
  git checkout 2c7d6f5   # 审阅时的上游 commit；需复核
  # 按仓库 README 安装；Fast Downward 在捆绑的 downward/ 下
  ```
  先做 `reachability.py`（纯 Python），不要把 M2 卡在 PDDLStream 安装上。
- `symbolic_unreachable` 不要依赖 stock `pddlstream.solve()` 的返回值；它默认 `max_time=INF`，无解时只返回 `(None, INF)`。
- `Graspable` 的语义：当前实现是“方块中心化”的保守判据；圆盘 false 是形状/尺寸共同导致，不要把它当成物理不可抓的证明。

### M3 · 双臂协调控制与原语

**目标**：脚本共持托盘可行；单臂故障协调停；安全注入触发 `safety_stop`。

**要建的文件**：

| 文件 | 内容 |
| --- | --- |
| `src/embodied_agent/control/impedance.py` | 每臂关节力矩阻抗；`tau = qfrc_bias - qfrc_passive + Kp(q*-q) + Kd(0-qvel)`；`mj_step1→控制→mj_step2` |
| `src/embodied_agent/control/relative_jacobian.py` | `J_rel = J_right - Ad(T_left^{-1}T_right) J_left`；单测相对位姿 |
| `src/embodied_agent/control/internal_force.py` | 抓取矩阵零空间 `W h_int=0`；负载分配 `αL+αR=1`；内力估计 |
| `src/embodied_agent/control/qp.py` | HQP-lite：安全/碰撞 > 相对位姿 > 绝对位姿 > 冗余；DAQP/quadprog；500 Hz p99 |
| `src/embodied_agent/execution/executor.py` | macro-action 执行、动作边界观测、段末重规划、超时/安全返回 |
| `src/embodied_agent/execution/primitives.py` | `MoveToPose/MoveRelative/MoveJoint/Grasp/Release/Cohold/BimanualMove/MaintainRelativePose/Handover/EstablishContact/CompliantMove/ApplyWrench/MaintainConstraint/Wait/Observe` |
| `src/embodied_agent/safety/monitor.py` | 扩展：RUN/SLOW/COORD_STOP/HOLD/SAFE_STOP/FAULT；`stop_scope`/`stop_category`；接触力/自碰撞/finger-table/内力/滑移/命令新鲜度；恢复 |
| `tests/test_relative_jacobian.py` | `J_rel` 与有限差分一致 |
| `tests/test_internal_force.py` | `W h_int=0`；负载分配求和 1 |
| `tests/test_control_loop.py` | 力矩命令闭环（命令 50 Nm 读到 ~50 Nm）；500 Hz 计时 |
| `tests/test_safety_state_machine.py` | 超力/禁止接触/臂-臂距离触发；共持时 `cell` 级协调停 |

**验收**：

- [ ] 脚本共持托盘：倾角 <5°，相对位姿 ≤10 mm/5°，内力 30–45 N，无安全停机。
- [ ] 单臂故障时 `cell` 级协调停，托盘不掉落；`safety_stop` 后可按状态机恢复或干净中止。
- [ ] 注入超力/禁止接触，安全监控停机并返回 `safety_stop`。
- [ ] 记录控制频率、QP p99、最大接触力、同步误差。

### M4 · 双臂 DSL、编译与注册

**目标**：同一份 DSL 编译出 PDDL Action、PDDLStream stream（含 domain facts）、执行程序、验证规则；注册表带 scope/domain version。

**要建/改的文件**：

- `skills/compiler.py`：从 PDDL scaffold 扩到完整 PDDL Action/Stream/程序/验证规则；目标连通性检查；计划等价定义。
- `planning/symbolic/domain.py`：接收编译产物，生成 `:action`/streams/初始事实。
- `skills/registry.py`：`scope`（质量/摩擦/尺寸/位姿噪声/力区间）、`domain_version`、同名多版本选择/遮蔽。
- `validation/l1_geometry.py`：双臂 IK、闭链 IK、arm-arm/config-traj/traj-traj 碰撞、成对抓取。
- `validation/l2_rollout.py`：单快照试运行；接触力/位移/相对位姿/内力/同步/滑移。
- `validation/l25_semantic.py`：正测试 + 逐前提 near-miss + add/del 与观测 delta + frame + effect precision/recall。
- `validation/l3_distribution.py`：feedback/confirmation 拆分；SPRT；负例覆盖 L0–L3。
- `tests/test_l1_l2_l25.py`、`test_l3_splits.py`、`test_domain_version.py`。

**验收**：

- [ ] 用 DSL 重述 `Pick/Place` 与 `Cohold/CoupledMove`；含未知原语、未绑定参数、无判据效果、限值越界、未同步、`load_share≠1` 的样例被拒绝。
- [ ] L2.5 能拒绝“执行成功但效果模型错误”的候选（near-miss）。
- [ ] 注册表重启加载通过；旧计划在 macro-action 边界失效。

### M5 · Oracle 双臂技能与验证分布

**目标**：手写 Oracle `bimanual_carry` + `handover`，建立验证分布，跑通 L0–L3。

**要建的文件**：

- `benchmarks/oracle_skills/bimanual_carry.yaml`：人类 only，进程/FS 级隔离；Agent 不可访问。
- `benchmarks/validation/`：分布生成器（相对布局、质量 ±20%、摩擦 ±30%、镜像、位姿噪声 5 mm、控制延迟）。
- `benchmarks/holdout/`：预注册、SHA256 封印；M7 前不访问。
- `tests/test_oracle.py`、`test_validation_distribution.py`。

**验收**：

- [ ] Oracle 在 T1 每类 ≥90%（报告 Wilson CI）；单臂基线 0/50；无安全越界。
- [ ] 记录相对位姿、内力、最小臂距、滑移、同步误差。
- [ ] holdout 在 M4 结束前生成并封印；M5 日志不含 holdout scene ID。

### M6 · LLM 自主生成、验证与重规划

**目标**：从仅含单臂 `Pick/Place` 的库开始，LLM 生成双臂技能，经 L0–L3 注册并完成 T1。

**要建的文件**：

- `agent/tools.py`：`get_world_state/get_available_skills/plan_task/execute_plan/diagnose_failure/generate_skill/validate_skill/register_skill`；LLM-Modulo 表述。
- `agent/prompts/`：system prompt、工具 schema、few-shot（不要用 `pull_object` 的完整推法；Oracle 目录不可见）。
- `agent/loop.py`：候选生成/修正、预算、诊断混淆矩阵、JSONL 日志。
- `tests/test_agent_tools.py`、`test_diagnosis_rules.py`。

**验收**：

- [ ] 30–50 次独立 run（新进程 + 新库 + 新 LLM 上下文 + `SeedSequence.spawn` 子流）。
- [ ] 报告注册率、修正轮数、token、墙钟、USD；验证器拒绝超力/未同步/超内力候选。
- [ ] 主场景 `state_hash` 与验证前一致；holdout 不泄漏。

### M7 · 留出场景复用与评测

**目标**：跨进程/跨布局/跨相对位姿复用；完成消融、统计、视频、复现包。

**要建的文件**：

- `scripts/eval_m7.py`：读取封印 holdout，加载注册技能，跑 T1；输出 JSONL/CSV/图表。
- `scripts/render_demo.py`：从 rollout 日志渲染最终视频（见 §7）。
- `docs/EVALUATION.md`：analysis plan、样本量、统计方法、停止规则。
- `tests/test_holdout_seal.py`。

**验收**：

- [ ] 每类 50–100 场景；Wilson CI；McNemar/Holm；单臂/独立双臂/顺序双臂等对照齐全。
- [ ] 最终 T1/T2 视频；失败/消融视频也保留。
- [ ] 复现包：版本/commit/Docker digest/seed 树/日志 schema/prompt 与响应 hash。

---

## 6. 已经踩过的坑（不要重复）

1. **`MjSpec.attach` 的 id remap bug**：同一个 child spec attach 两次会报 tendon/exclude id 错误。必须**每条臂加载一个 fresh child spec**；并删除 child 的 keyframe（否则合并后 qpos 长度不对）。
2. **`add_exclude` 的字段名**：是 `bodyname1/bodyname2`，不是 `body1/body2`。
3. **Menagerie 力矩改造**：直接 `<motor class='panda'>` 会被 `ctrlrange` 钳到 ±2.8973 Nm（joint5–7 更小）。必须逐字段改 `gainprm/biasprm/biastype/dyntype/ctrllimited/ctrlrange/forcerange`；代码里已有 `_convert_arm_actuators_to_torque`，并有 50 Nm 单测。
4. **`qfrc_bias` 不含 `qfrc_passive`**：Menagerie `dof_damping=1`，控制律要减 `qfrc_passive`；`mj_step` 后读 bias 是上一状态，用 `mj_step1→控制→mj_step2`。
5. **`mj_geomDistance` 需要 `fromto` 参数**：传 `None`。
6. **快照**：`mjSTATE_PHYSICS` 不含 warmstart/ctrl；`mj_setState` 后必须 `mj_forward` 才能读观测/接触力；M1 的 replay 测试是 100 步逐位相等。`mj_resetData` 的 qpos0 在 Menagerie Panda 上有自碰撞（ncon=10），所以 `reset` 用自定义 ready pose，不用 qpos0。
7. **MuJoCo 摩擦规则**：同优先级 geom 的 contact friction 取 `max`。只设托盘 0.4 会被桌面默认 1.0 掩盖；tray-table 用 `<pair>`（5 个 friction 值、`solimp` 5 个值）。代码里 `_configure_contacts` 已处理 tray-table；box/disk 后续补 pair。
8. **YAML flow scalar**：`add: [AtPose(o, p2)]` 会被 PyYAML/ruamel 拆坏；DSL v2 用结构化对象 `{pred: AtPose, args: [o, p2]}`。Pydantic 的 `del` 用 alias。
9. **夹爪力尺度**：Menagerie actuator8 在 50 mm 开口约 2.5 N tendon / 1.25 N 每指；真实 Franka Hand 30–70 N。T1 用 0.5 kg 仿真代理；真机 4.5 kg 需重标定。
10. **工作空间**：home/stow 的 EE z≈1.37 m，`configs/global_limits.yaml` 的 `z_max=1.45` 是包含 stow 的监控范围；任务区仍是 0.72–1.20 m。
11. **视频相机**：正视（azimuth≈0°）两臂重叠；用侧视（azimuth≈90°）。`MUJOCO_GL=glfw` 可用；EGL/OSMesa 在本机失败；无显示器用 `xvfb-run`。
12. **PDDLStream 未安装**：先做纯 Python reachability；PDDLStream 安装/编译可能是 M2 的最大时间坑，建议单独 spike。

---

## 7. 视频交付要求（用户明确要求）

**已生成**：

- [`artifacts/m1_dual_panda.mp4`](../artifacts/m1_dual_panda.mp4)
- 6 s，640×360，20 fps，H.264，侧视，双臂可见；内容：双臂在 home pose，托盘/方块/圆盘在桌面，镜头缓慢环绕。**这是 M1 管线验证，不是最终任务视频。**

**最终必须交付**：

1. **T1 成功视频**：双臂共持托盘，从起点搬到目标区；侧视/斜前视，能同时看到两臂、托盘水平、目标区；画面叠加场景 ID、成功/失败、倾角、相对位姿误差、内力、同步误差。
2. **T1 失败/消融视频**：至少包含单臂 mask（第二臂禁用）和“独立双臂无协调”对照；不要只剪成功片段。
3. **T2 视频**：一臂扶持、一臂插入。
4. **可选**：LLM 生成时间线（候选 DSL → L2.5/L3 → 注册 → 重规划）。

**做法**：

- 用 [`scripts/render_video.py`](../scripts/render_video.py) 的渲染/编码管线；把 `env.step()` 换成 rollout 日志回放或脚本轨迹。
- 相机：`lookat=[0,0,0.95]`、`distance≈2.2`、`elevation≈-15°`、`azimuth≈90°`；需要时小幅 orbit。
- 叠加文字/指标：PIL `ImageDraw`；不要用会遮挡机械臂/托盘的大色块。
- 编码：`ffmpeg -framerate 20 -i frame_%05d.png -c:v libx264 -pix_fmt yuv420p`。
- 分辨率：640×360 足够快速迭代；最终可 1280×720。
- 无显示器：`xvfb-run -a env MUJOCO_GL=glfw ...`。
- 验收：视频里能看清双臂和托盘；失败帧不剪掉；指标与日志一致；同一命令可复现。

---

## 8. 统计与评测（M5–M7 必须遵守）

- M1/M2/M3 功能验收：固定种子 + 少量 smoke，不声称总体成功率。
- M2/M4 的 20 场景只作 smoke/regression；18/20 的 Wilson 95% CI 是 [0.699, 0.972]，不能声称 ≥90%。
- 要用 Wilson 下限证明 ≥90%：至少 35/35；估计 90%±5% 需 n≈139。
- M5 L3：feedback 约 10 场景（可见、可重复）+ confirmation ≥100 或 SPRT（H0=0.8/H1=0.9，α=0.05、β=0.2）。
- M5 生成：30–50 次独立 run；run = 新进程 + 新库（仅 Pick/Place）+ 新 LLM 上下文 + `SeedSequence.spawn` 子流。
- M6/M7：每类 50–100 场景；报告 Wilson CI，不把 80% 当硬保证；安全 0/20 单侧上限 13.9%，0/30 为 9.5%。
- 消融：McNemar 精确检验 b=4 p=0.125、b=5 p=0.0625、b=6 p=0.031；20 对只能检测大效应；预注册主对比，其余 Holm。
- holdout：M4 结束前生成 + SHA256 封印；M7 只跑一次；M5 日志/提示词不得出现 holdout scene ID；技能版本选择规则预注册。

---

## 9. 复现与日志

- Pin：MuJoCo 3.4.0、PDDLStream commit、Fast Downward commit、Menagerie commit、Python 3.11、Docker digest（如果做）。
- 种子：`SeedSequence(entropy).spawn`；记录 root entropy/spawn key；不要只记一个 int。
- LLM：exact snapshot ID、`system_fingerprint`、temperature、top_p、max_tokens、seed、tool schema/prompt hash、request ID。
- 日志 JSONL schema：见 `TASKS.md` 附录 E。每个 run 记录 `state_hash`、`domain_version`、`skill_version`、plan、per_step、failure_type、coordination 指标、tokens/USD/wall_time。
- 视频与日志绑定：视频文件名包含 `run_id`；指标叠加从同一份日志读取。

---

## 10. 开放决策（接手人需要拍板）

1. **平台**：2×Panda（当前代码）vs FR3/FR3 Duo。若换 FR3，需要改 `configs/platform_dual_panda.yaml`、`dual_panda.py` 的执行器/夹爪/关节名，并重跑 M1 测试。
2. **T1 仿真质量**：0.5 kg 代理是否足够支撑“必须双臂”的结论？建议做单臂 mask 实验（M2）先验证；若单臂能完成，需改任务（更大把手间距/更高目标/窄通道）或加强夹爪模型。
3. **规划器**：PDDLStream 安装/编译成本高；是否先用纯 Python 符号规划 + 自研 stream 调度？建议先做 reachability + 简化 TAMP，再决定。
4. **`pull_object`**：当前只作 DSL fixture/负样例；是否作为 M5.5 扩展，需另立里程碑。
5. **视频最终形式**：是否要英文旁白/字幕？是否需要失败对照剪辑？用户明确要“看视频”，至少要有 T1 成功 + 失败对照。
6. **LLM**：用哪家/哪个 snapshot？成本预算？是否需要本地模型？M6 前定。

---

## 11. 交接验收清单（接手人第一天）

- [ ] 读 `TASKS.md` §0/§1.2/§3/§9、本文件、`M2_M5_IMPLEMENTATION.md`、`EVALUATION.md`。
- [ ] `PYTHONPATH=src pytest -q` → 82 passed（含 M6 测试）。
- [ ] `PYTHONPATH=src python scripts/smoke_m1.py` → PASS。
- [ ] 看 `artifacts/showcase_dual_arm.mp4`（T1 成功/单臂失败/T2 插孔）与 M1 管线视频。
- [ ] `MUJOCO_GL=glfw ... render_demo.py --mode all` 能重新生成视频。
- [ ] `PYTHONPATH=src python scripts/seal_holdout.py --verify` → SEAL OK。
- [ ] 查看 `artifacts/eval_m5_oracle.json`（feedback/confirmation 成功率与 SPRT）。
- [ ] 确认 Menagerie 路径；若不是 `/home/xiaomeng/mujoco/...`，改配置。
- [ ] 从 M6 的 `agent/tools.py` + prompts + loop 开始；M6 前不读 holdout。

---

## 12. 关键背景（审阅结论，供理解“为什么这样改”）

- 单臂稿的 P0：DSL 按字面不可解析；力矩执行器被 `ctrlrange` 静默钳位；快照可在损坏时通过；`symbolic_unreachable` 没有产生算法；L0–L3 验证程序但不验证算子；20 场景统计欠功效；holdout 未预注册；安全限值与物体物理不符。
- 双臂专项：当前单臂 PDDLStream 计划是顺序动作，无法表达共持/交接/同步；省略 arm 参数的符号状态无法表达任务分配；`ApplyWrench`/`MaintainConstraint` 被推迟但双臂首版必需；需要 HQP-lite/相对雅可比/内力/协调停机。
- 修订版 B-lite 的取舍：保留单臂资产作为回归/反事实；双臂主任务 T1；v1 原子 macro-action；0.5 kg 仿真代理；统计与 holdout 预注册。
- 详细审阅见 `docs/reviews/single_arm_review.md` 与 `docs/reviews/dual_arm_review.md`；**2026 文献引用需逐篇复核**，不要把“待核实”条目直接写进论文。

---

**一句话**：M1 已能跑、能测、能出视频；接下来按 `TASKS.md` 的 M2–M7 做，先把 reachability 诊断器做出来，再把双臂 TAMP/控制/验证/LLM 闭环接上；最终必须交 T1 成功 + 失败对照视频。
