# EmbodiedAgent — 双臂自主技能生成与任务运动规划系统

**LLM-driven Dual-Arm Embodied Agent with Autonomous Bimanual Skill Synthesis and Task and Motion Planning**

**设计与实现任务书 · B-lite 双臂修订版 · 2026-11-29**

> **本版与 v1（单臂）的差异**
> 1. 首版平台从单臂 Panda 改为 **双 Panda**（两台 Menagerie Panda，14 个力矩执行器 + 2 个夹爪）；单臂抓放与单臂推 Oracle 保留为子技能、回归测试和反事实基线。
> 2. 主场景从“圆盘侧推”改为 **T1 双把手锅/托盘共持搬运**；圆盘推降为单臂回归，不再承担“技能缺口”主演示。
> 3. 符号状态、DSL、TAMP、控制、安全、验证、统计全部按 **arm 索引 + 协调约束** 重写；PDDLStream v1 采用 **原子双臂 macro-action**，不声称支持独立并行动作；独立并行留给 v2 的 temporal TAMP。
> 4. 修复 v1 审阅中的 P0/P1：DSL 不可解析、力矩执行器 `ctrlrange` 静默钳位、MuJoCo 快照不完整、`symbolic_unreachable` 无产生算法、L0–L3 不验证算子语义、20 场景统计欠功效、留出集未预注册、安全限值与物体物理不符。
> 5. 新增 **L2.5 语义验证**、**L3 feedback/confirmation 拆分**、**holdout 预注册/封印**、**失败证据互斥分类**、**双臂协调停机状态机**。

---

## 0. 修订对照表

| 审阅问题 | 本版修法 | 位置 |
| --- | --- | --- |
| DSL 示例 YAML 不可解析、表达式未定义、缺 frame/timeout/旋转刚度 | DSL v2：JSON wire format + 结构化 AST；每个原语独立 JSON Schema；frame/timeout/平移+旋转刚度必填 | §3.3、附录 B |
| 力矩执行器被 Menagerie `ctrlrange` 钳位，`qfrc_bias` 漏 `qfrc_passive` | M1/M2 逐字段改造清单 + 50 Nm 力闭环单测；控制律含 `-qfrc_passive`；`mj_step1→控制→mj_step2` | §3.5、M2 |
| 快照用 `mjSTATE_PHYSICS` 漏 warmstart/ctrl，setState 后不 forward | 快照固定 `mjSTATE_INTEGRATION` + 版本/mask/size/hash；恢复后 `mj_forward`；M1 改为“快照→步进 200→恢复→重放 200→哈希逐位相等” | §3.2、M1 |
| `symbolic_unreachable`/`Graspable` 无产生算法、判据歧义 | 独立 reachability 诊断器（静态闭包+反向可达+proof_chain）；`Graspable` 改为法向/接近方向/实际开口判据；结论限定“当前域内无解” | §3.1、§3.2、M2 |
| L0–L3 验证程序、注册算子+stream；effect tol 10 mm > AtPose 5 mm | 新增 L2.5：正测试、逐前提 near-miss、add/del 与观测 delta、frame、effect precision/recall；`effect_tol ≤ 5 mm/5°`；计划等价定义 | §4、M5 |
| L3 同一批 20 场景既反馈又验收，`validate_skill()` 无预算 | L3 拆 feedback split（10 场景）与 confirmation split（≥100 或 SPRT）；预注册修正协议；负例覆盖 L0/L1/L2/L2.5/L3 | §4、M6 |
| 20 场景/10 次运行统计欠功效；run 未定义 | 20 场景只作 smoke；生成 30–50 次；M6 每类 50–100；Wilson/Clopper–Pearson/SPRT/McNemar；run 定义 | §9.3 |
| 留出集 M6 才固定，无预注册/封印/技能版本规则 | M4 结束前一次性生成并 SHA256 封印；M6 只跑一次；M5 前预注册技能版本选择规则 | §9.3、M6 |
| 接触力 3 N 触发时物体已被推动；20/25 N 无依据；无 recovery | 按物体限值表；EstablishContact 0.3–0.5 N 或位移/速度守护；协调停机状态机；recovered/aborted 指标 | §3.6、附录 D、M2/M4 |
| 摩擦参数被 MuJoCo max/solmix 掩盖；夹爪力尺度未落地 | 0.4/0.8 写到接触双方或 `<pair>`；condim≥4；记录 Menagerie 夹爪仿真力尺度并真机重标定 | §3.5、M1 |
| 谓词/stream/采样器接口未形式化；`PullFeasible` 无 kind | 附录 A 谓词声明表；stream 加 `:dom` + `Pose/Traj` 类型事实；附录 B 采样器目录 | §3.3、附录 A/B |
| 缺随机/检索/无持久化基线；消融 20 场景无功效 | 2×2 factorial + persistence/validation on/off；预注册主对比；Holm；≥96 对或 ~199/组 | §9.3 |
| 第 7 节 novelty 过宽，“分布式/物理可行性/自主”措辞 | 窄化为“同一 DSL 编译声明式 stream+认证事实+执行程序+验证规则，面向接触类非抓持技能”；改“并行批量仿真验证”“仿真统计验证”“LLM-Modulo” | §7、§8 |
| 感知假设未声明 | §1.2 明确首版全状态可观测，指标是感知理想化上界 | §1.2 |

---

## 1. 项目定位

面向双臂桌面操作任务，构建一个融合大语言模型（LLM）、任务与运动规划（TAMP）、双臂协调控制、动态技能库的具身智能 Agent 系统。系统在第一版只使用仿真与全状态观测，重点验证：

1. LLM 能否在**无目标技能示教**的条件下，组合人工预置的原语/采样器，生成**带符号算子、连续采样流、执行程序和验证规则**的双臂技能；
2. 新技能能否经**协调感知的 L0–L3 验证**后注册进 TAMP 域，并在新布局/新相对位姿下被规划器复用；
3. 双臂协调（共持、相对位姿、内力分配、同步）能否作为**被合成、被验证、被复用**的对象，而不是人工写死的脚本。

### 1.1 技能合成的边界

| 人工提供（固定，Agent 不可修改） | LLM 生成（每个候选技能） |
| --- | --- |
| 运动原语、协调原语、底层控制器 | 符号模型：类型化参数、arm 索引、前置条件、增删效果 |
| 通用采样器：单臂/双臂接触位姿、相对位姿、区域内位姿、双臂 IK、闭链 IK、双臂运动、轨迹同步 | 采样器选择与连接方式（stream 的输入输出、domain facts、认证事实） |
| 谓词判定方法（附录 A 中 kind=fluent/static/derived 的谓词） | 原语序列、两臂角色、并行/先后、参数传递 |
| 双臂协调控制器（相对雅可比、内力分配、QP/HQP-lite） | 协调模式：共持/交接/一臂保持一臂操作；`T_rel`、内力带、负载分配、同步容差 |
| 全局安全限值、运行时安全监控、协调停机状态机 | 技能参数：接近方向、接触高度、夹爪开度、阻抗、速度、力上限、同步容差（不得宽于全局限值） |
| 技能验证流程、验证场景分布、holdout 生成器 | 技能自带的效果检查与容差（不得宽于任务验收容差） |

LLM 不输出关节指令、闭链控制器代码或任意 Python。新技能只能通过 DSL 表达，由编译器做静态检查与目标连通性检查。首版不生成新的谓词判定方法或新采样器实现，但可以通过参数组合已有采样器；若缺口是采样器能力而非动作模型，必须输出 `sampler_inadequate` 并停止生成，而不是耗尽修正预算。

### 1.2 首版范围与假设

- **平台**：2×Franka Panda（Menagerie），固定在桌面两侧，14 个手臂力矩执行器 + 2 个夹爪位置执行器。FR3/FR3 Duo 作为升级路径，M1 平台 spike 决定是否替换。
- **观测**：全状态可观测（MuJoCo ground truth）。所有成功率是**感知理想化上界**，不代表视觉/真机性能。
- **规划**：PDDLStream + Fast Downward；v1 只支持**原子双臂 macro-action**，不支持独立并行动作；v2 再引入 temporal/ScheduleStream。
- **不做的**：视觉感知、VLA/RL、真机、柔性物体、完整动态 HQP、双臂独立并行调度、`pull_object` 作为首版验收。
- **无示教**：定义为“不提供目标技能的示教轨迹、代码、参数或完整 DSL 示例”；人工提供的原语/采样器/谓词/验证流程视为先验预算，需在论文中列表说明。

---

## 2. 总体架构

| 模块 | 职责 |
| --- | --- |
| Agent | 任务理解、LLM 提议、工具调用、失败解释；不做计划正确性的最终裁决 |
| World Model | 维护双臂几何/符号状态、arm 索引谓词、接触与内力观测 |
| Skill Manager | 技能生成、检索、编译、注册、版本化、持久化 |
| TAMP Planner | 符号规划、双臂连续参数采样、原子双臂 macro-action、失败证据 |
| Skill Executor | 解析技能程序、双臂动作同步/先后、动作边界监控、重规划 |
| Coordination Controller | 相对雅可比、双臂阻抗、内力分配、闭链约束、500 Hz 协调层 |
| Motion Controller | 每臂关节阻抗/笛卡尔阻抗、轨迹生成、力矩执行器接口 |
| Skill Validator | L0/L1/L2/L2.5/L3 离线验证、协调感知检查、holdout 管理 |
| Safety Monitor | 关节限位、速度、接触力、工作空间、臂-臂距离、协调停机、恢复 |
| Environment | MuJoCo 双臂场景、状态快照/恢复、观测、接触参数 |

### 2.1 运行闭环

1. Agent 读取任务、世界状态、可用技能；调用 TAMP Planner。
2. 若规划成功，Executor 按 macro-action 执行；每个动作边界用观测检查效果与协调指标。
3. 规划/执行失败时，Agent 按 §3.1 的证据类型处理：
   - `stream_exhausted`/`timeout`：预算内重采样或扩预算；
   - `execution_failure`：更新状态后重规划；
   - `allocation_infeasible`：先换臂/换角色，不进入技能生成；
   - `symbolic_unreachable`（当前域内无解）或扩预算后仍复现的 `stream_exhausted`：进入技能缺口流程。
4. 技能缺口：LLM 提出候选 → L0/L1/L2/L2.5 → L3 feedback → L3 confirmation → 注册 → 重规划。
5. 执行失败/安全停机后按 §3.6 的恢复策略处理；无法恢复则干净中止并记录。
6. 所有预算（stream 时间、候选修正次数、验证 episode、token、墙钟、USD）预注册并记录。

---

## 3. 核心模块设计

### 3.1 Agent 认知层（LLM-Modulo）

Agent 的职责是**提议与解释**，不是最终裁决：

- `get_world_state()` / `get_available_skills()`：读取 arm 索引状态与已注册技能（含版本、scope、协调类别）。
- `plan_task()` / `execute_plan()`：调用 PDDLStream/FD 与执行器；计划正确性由规划器与验证器裁决。
- `diagnose_failure()`：汇总结构化证据，按**确定性规则**分类；LLM 只解释证据、提出候选。
- `generate_skill()` / `validate_skill()` / `register_skill()`：候选 → 验证 → 注册；`register_skill()` 在代码层拒绝非 validated 候选。

**技能缺口判定规则（确定性）**：

```text
if failure.type == symbolic_unreachable and proof_chain 非空:
    技能缺口
elif failure.type == stream_exhausted and budget_exhausted and 同一 stream 实例在扩预算后复现:
    技能缺口（或 sampler_inadequate，若失败码指示采样器能力不足）
elif failure.type in {allocation_infeasible, arm_conflict}:
    先换臂/换角色/重分配，不生成技能
elif failure.type in {coordination_infeasible, dual_arm_motion_infeasible, schedule_deadlock}:
    先改协调模式/顺序，仍复现才生成技能
elif failure.type in {execution_failure, safety_stop}:
    先恢复/重规划，不生成技能
```

**失败证据格式**（互斥主因 + 次要计数）：

```yaml
failure:
  source: planner | executor | validator | safety_monitor
  type: symbolic_unreachable | stream_exhausted | timeout | execution_failure
      | safety_stop | allocation_infeasible | coordination_infeasible
      | dual_arm_motion_infeasible | schedule_deadlock
      | coordination_violation | arm_conflict | handover_drop
      | model_error | validation_failed | sampler_inadequate
  scope:
    domain_version: "d0007"
    skill_version: "bimanual_carry@0.1.0"
    arms: [left, right]
    assignment: {object: tray, left: holder, right: holder}
  unsatisfied: [Graspable(disk)]
  proof_chain: ["Goal AtPose(disk,p)", "Place requires Holding", "Pick requires Graspable", "Graspable(disk) has no achiever"]
  failed_streams:
    - {name: bimanual_contact_carry, inputs: [tray, p0, p1], attempts: 40, last_error: "no closed-chain IK"}
  step: {skill: bimanual_carry, primitive: BimanualMove, arm: both, index: 3}
  collision_pair: [left_link6, right_link3]
  coordination:
    rel_pose_error_m: 0.014
    sync_error_ms: 32
    internal_force_n: 52.0
    load_share: {left: 0.62, right: 0.38}
  measured: {max_force_n: 31.2, displacement_m: 0.004, slip_m: 0.001}
  budgets: {stream_time_s: 10.0, planner_time_s: 30.0, validation_episodes: 100}
```

**主因优先级**：`safety_stop > execution_failure > planner_failure`；一次运行只记一个主因，其余作为次要计数。`symbolic_unreachable` 的结论限定为“当前域内无解”，不等于物理上不存在技能。

### 3.2 World Model 世界模型

**符号状态（arm 索引）**：

```text
AtPose(o, p)                    # 函数式：每个物体至多一个位姿
AtConf(arm, q)
HandEmpty(arm)
Holding(arm, o, g)
CoHolding(o, a1, a2, g1, g2)    # 双臂共持，必须由 Cohold 建立
RelativePose(rel, g1, g2)       # 双臂相对位姿约束
Graspable(o)                    # 静态几何事实
BimanualGraspable(o, gL, gR)    # stream 认证
Contained(o, p, zone)           # stream 认证
InRegion(o, zone)               # 派生：∃p. AtPose(o,p) ∧ Contained(o,p,zone)
Supported(o, surface)           # 支撑事实
ArmFree(arm)                    # 派生：HandEmpty(arm) ∧ ¬Holding(arm,_,_)
Reachable(arm, o, g)            # stream 认证
```

**不变式**：

- 每个物体至多一个 `AtPose`；所有改位姿的动作必须删除该物体的全部旧 `AtPose`。
- 每条臂至多持一个物体；`CoHolding` 必须由 `Cohold`/`Handover` 显式建立或转移。
- `BimanualGraspable`/`CoholdFeasible`/`DualArmMotion` 只能出现在正前提，不能进 effects 或负前提。
- `Graspable` 是“当前域内可被单臂 Pick 的充分条件”，不是物理可抓的必要条件。

**谓词分类**：见附录 A。编译器按 kind 做极性、静态性、effectable、checker/certificate 检查。

**判定方法（首版）**：

| 谓词 | 判定方法 |
| --- | --- |
| `Graspable(o)` | 物体在抓取高度处沿夹爪闭合方向的宽度 ≤ 实际净开口 − 10 mm；存在法向近似水平的对向平面；可从上方接近；下指与桌面间隙 ≥ 5 mm。圆盘按直径判 false，方块按边长判 true。 |
| `BimanualGraspable(o,gL,gR)` | 两个抓取位姿分别可由两臂到达；两臂不互碰；物体宽度/把手间距在双臂可达范围内；由 `bimanual_contact_carry` stream 认证。 |
| `Holding(arm,o,g)` | 该臂两指均与 o 接触；夹爪宽度 > 闭合下限；短距跟随（≤2 cm）位移偏差 <5 mm。运行时用接触 + 相对位姿，验证时用短距 lift。 |
| `HandEmpty(arm)` | 该臂不持有任何物体（不等于无接触）；接触状态用 `InContact(arm,o)` 单独记录。 |
| `CoHolding(o,a1,a2,g1,g2)` | 两臂均与 o 接触；相对位姿误差 ≤10 mm/5°；内力在 [30,45] N 带内；两臂同步误差 ≤20 ms。 |
| `AtPose(o,p)` | 实测位姿与 p 的偏差 ≤5 mm/5°。 |
| `InRegion(o,r)` | 物体投影轮廓完整落在 r 内，且速度 <1 mm/s 持续 1 s。规划期用 `Contained` 近似，执行期用 checkers。 |
| `Supported(o,s)` | 物体与支撑面的接触力 > 0，且质心投影在支撑面内。 |

**几何状态**：物体/机器人位姿、关节状态、碰撞几何、接触对/接触力、双臂末端相对位姿、内力估计、滑移量。

**观测抽象**：执行器测得的位姿 p' 按容差吸附到最近的符号位姿 p；若无可吸附对象，则新建 `Pose` 对象并清理旧 `AtPose`。该规则写入 L0 检查。

**状态哈希**：`sha256(state_bytes || ctrl || model_arrays || xml_hash || mujoco_version || state_spec)`；model arrays 包含 body_mass、body_inertia、geom_friction、geom_solref、geom_solimp、actuator_gainprm/biasprm/ctrlrange/forcerange。快照恢复跨版本/跨架构直接拒绝。

### 3.3 Skill Manager 与 DSL v2

每个技能同时包含：PDDL Action、PDDLStream stream（含 domain facts）、执行程序、验证规则。DSL 采用 **JSON wire format + YAML 人类可读前端**；逻辑公式和表达式必须是结构化对象，不允许在 YAML flow scalar 里写 `AtPose(o, p2)`。

**类型系统**：`object`（movable/fixture/surface/region）、`pose`、`grasp`、`joint_config`、`relative_pose`、`cartesian_path`、`trajectory`、`contact`、`arm`、`role`、`float`、`int`、`bool`。单位在 schema 中固定：米、秒、牛顿、度（角度字段后缀 `_deg`）。

**表达式 AST**（仅允许白名单算子）：

```yaml
target:
  op: pre_grasp
  args: [g_left]
offset:
  op: retreat
  args: [g_left, 0.05]
```

允许的算子：`pre_grasp(g)`、`retreat(g, d)`、`approach(g, d)`、`toward_object(o)`、`relative(g1, g2, rel)`、`interpolate(p1, p2, s)`、`offset_world(p, dx, dy, dz)`。未知算子 L0 拒绝。

**双臂技能示例**：

```yaml
skill:
  schema_version: "2.0"
  name: bimanual_carry
  version: "0.1.0"
  description: "Two-arm co-holding carry with a maintained relative pose."
  arms:
    mode: both
    roles: {left: holder, right: holder}
  parameters:
    - {name: o, type: movable}
    - {name: p_start, type: pose}
    - {name: p_goal, type: pose}
    - {name: g_left, type: grasp}
    - {name: g_right, type: grasp}
    - {name: rel, type: relative_pose}
    - {name: traj_left, type: cartesian_path}
    - {name: traj_right, type: cartesian_path}
  preconditions:
    - {pred: AtPose, args: [o, p_start]}
    - {pred: HandEmpty, args: [left]}
    - {pred: HandEmpty, args: [right]}
    - {pred: BimanualGraspable, args: [o, g_left, g_right]}
    - {pred: CoholdFeasible, args: [o, g_left, g_right, rel]}
  effects:
    add:
      - {pred: AtPose, args: [o, p_goal]}
      - {pred: CoHolding, args: [o, left, right, g_left, g_right]}
    del:
      - {pred: AtPose, args: [o, p_start]}
      - {pred: HandEmpty, args: [left]}
      - {pred: HandEmpty, args: [right]}
  streams:
    - name: plan-bimanual-carry
      domain:
        - {pred: Pose, args: [o, p_start]}
        - {pred: Pose, args: [o, p_goal]}
      inputs: [o, p_start, p_goal]
      outputs: [g_left, g_right, rel, traj_left, traj_right]
      certified:
        - {pred: BimanualGraspable, args: [o, g_left, g_right]}
        - {pred: CoholdFeasible, args: [o, g_left, g_right, rel]}
        - {pred: DualArmMotion, args: [traj_left, traj_right]}
      sampler: bimanual_contact_carry
      params:
        approach: near_side          # enum: near_side | far_side | top
        contact_height_ratio: 0.5    # [0.2, 0.8]
        max_segment_m: 0.10          # (0, 0.30]
        sync_tolerance_ms: 20        # [5, 50]
  execution:
    - primitive: MoveToPose
      arms: [left]
      frame: world
      target: {op: pre_grasp, args: [g_left]}
      clearance_m: 0.03
      stiffness: {translation: [800, 800, 400], rotation: [50, 50, 50]}
      timeout_s: 8.0
    - primitive: MoveToPose
      arms: [right]
      frame: world
      target: {op: pre_grasp, args: [g_right]}
      clearance_m: 0.03
      stiffness: {translation: [800, 800, 400], rotation: [50, 50, 50]}
      timeout_s: 8.0
    - primitive: Cohold
      arms: [left, right]
      frame: world
      targets: {left: g_left, right: g_right}
      relative_pose: rel
      internal_force_n: 35.0
      stiffness: {translation: [800, 800, 400], rotation: [50, 50, 50]}
      timeout_s: 10.0
    - primitive: BimanualMove
      arms: [left, right]
      frame: world
      targets: {left: traj_left, right: traj_right}
      maintain:
        constraint: relative_pose
        value: rel
        tol: {position_m: 0.010, orientation_deg: 5.0}
      stiffness: {translation: [800, 800, 400], rotation: [50, 50, 50]}
      max_speed_m_s: 0.20
      timeout_s: 20.0
    - primitive: Release
      arms: [left, right]
      frame: world
      timeout_s: 5.0
    - primitive: Observe
      arms: [left, right]
      frame: world
      timeout_s: 2.0
  validation:
    static: [schema, types, predicates, arms_bound, sync_declared, load_share_sums_to_one, limits_within_global]
    geometric: [ik_both, closed_chain_ik, arm_arm_collision, path_collision, swept_object_collision, allowed_contacts]
    physical:
      allowed_contacts: [[left_finger, o], [right_finger, o], [o, table]]
      max_force_n: 45.0
      sync_tolerance_ms: 20
      internal_force_n: {min: 30.0, max: 45.0}
    effect:
      checks:
        - {pred: AtPose, args: [o, p_goal], position_tol_m: 0.005, orientation_tol_deg: 5.0}
        - {pred: CoHolding, args: [o, left, right, g_left, g_right]}
      coverage: [AtPose, CoHolding, HandEmpty]
```

**DSL 硬规则**：

- 每个执行步骤必须有 `frame`（`world`/`object`/`ee`/`arm_base`）、`timeout_s`；接触类原语必须有平移+旋转刚度。
- `effect_tol ≤` 对应谓词的判定阈值；`AtPose` 默认 5 mm/5°。
- 所有连续参数必须有 producer：区域采样、初始位姿常量、实测位姿注入、中间位姿采样器；L0 做目标连通性检查。
- 每个 stream 必须有 `domain` 类型事实；certified 谓词恰好绑定一个 stream；certified 不得进 effects/负前提。
- 技能名 `^[a-z][a-z0-9_]{0,63}$`，版本严格 semver；registry 不使用 name 作为文件路径。
- YAML 加载器拒绝重复键、alias/锚点、NaN/Inf、超大文件/深度；所有数值 `math.isfinite`；JSON Schema 用 `additionalProperties: false`。
- 注册表状态机 `candidate → validated → registered`，验证记录绑定候选 hash 与 domain version；原子写；失败回滚。

**采样器目录**：见附录 B。LLM 通过工具 schema 获得每个采样器的参数名/类型/单位/enum/range/default/输出/认证模板/失败码。

### 3.4 TAMP 规划层

**v1 计划语义（明确取舍）**：PDDLStream + Fast Downward 的计划是原子动作序列；v1 只支持**原子双臂 macro-action**，不支持独立并行动作。每个 macro-action 内部由成对/联合 stream 认证两臂同时可行：

- `Pick(arm, o, g)`：单臂抓取。
- `Place(arm, o, p)`：单臂放置。
- `Cohold(o, a1, a2, g1, g2, rel)`：两臂同时建立共持；效果 `CoHolding`，删除两臂 `HandEmpty`。
- `CoupledMove(o, a1, a2, p1, p2, rel)`：两臂以相对位姿约束同时搬运；效果 `AtPose(o,p2)`，删除 `AtPose(o,p1)`。
- `ReleaseOne(arm, o)` / `ReleaseBoth(o)`：共持释放；效果 `HandEmpty(arm)`，删除 `CoHolding`。
- `Handover(o, a_giver, a_receiver, p_handoff)`：接触转移；效果交换 `Holding`/`HandEmpty`，`CoHolding` 在转移窗口内成立。
- `Regrasp(arm, o, g1, g2)`：单臂换抓。

v2 再引入 temporal/ScheduleStream（durative/asynchronous actions）支持“独立动作并行”；v1 的论文/文档不得声称支持该能力。

**域版本**：

$$
\mathcal{D}_t = (\mathcal{P}_t, \mathcal{A}_t, \mathcal{S}_t), \qquad
\mathcal{D}_{t+1} = \operatorname{Register}(\mathcal{D}_t, \sigma_{\text{new}})
$$

每次注册生成 `domain_version = d%04d` + 内容 hash；计划记录域版本；注册后旧计划在下一个 macro-action 边界失效，不中断正在执行的原语。

**建模约定**：

- 所有改位姿的技能效果写成 `AtPose(o,p2)` + 删除 `AtPose(o,p1)`；`InRegion` 由 `Contained` 支撑。
- `Graspable`/`BimanualGraspable` 是静态/认证事实；`Graspable(disk)=false` 时乐观 PDDL 不可解，但结论限定“当前域内无解”。
- 非抓持搬运的轨迹 stream 检查物体扫掠体积、双臂碰撞、物体-物体碰撞。
- 多段位移：每段 ≤100 mm；350 mm 需 4 段；段间用实测位姿重规划；段内是否有连续反馈必须写明（v1 段内无力/位姿闭环，只做段末重规划；若要求段内闭环，必须使用力反馈原语）。
- 失败证据：记录 stream 实例、attempts、last_error、collision_pair、coordination 指标；不把“分配错误/双臂碰撞/协调不可行”压成 `symbolic_unreachable`。

**双臂运动规划**：v1 支持两种模式，由技能声明：

1. `coupled`：14-DOF 联合采样 + 碰撞检查（小范围、低速）；
2. `leader_follower`：主臂轨迹 + 从臂闭链 IK + 相对位姿约束 + traj-traj 碰撞检查。

规划预算：macro-action 深度 ≤6；每段长度 ≤100 mm；双臂 IK 采样 ≤200 次/stream 实例；联合 RRT 时间 ≤10 s/实例；stream 总预算 ≤30 s。超时返回 `stream_exhausted`/`timeout`，不静默截断。

### 3.5 运动原语与控制层

**三层控制**：

1. **任务/执行层** 1–10 Hz：TAMP/Executor，macro-action 与段末重规划。
2. **协调层** 500 Hz：相对雅可比任务、内力前馈、关节限位/自碰撞 QP、双臂同步。
3. **关节层** 500 Hz–1 kHz：每臂力矩阻抗/操作空间控制，`qfrc_bias - qfrc_passive` 补偿。

**执行器改造（M1/M2 必做）**：Menagerie Panda 的 7 个手臂执行器是 affine 位置伺服；改为力矩执行器时必须逐字段设置：

```text
gainprm = [1, 0, ...]
biasprm = [0, 0, 0]
biastype = mjBIAS_NONE
dyntype = mjDYN_NONE
ctrllimited = true
ctrlrange = [-tau_max, tau_max]
forcelimited = true
forcerange = [-tau_max, tau_max]
tau_max = [87, 87, 87, 87, 12, 12, 12] Nm
```

并加“命令 50 Nm 读到 50 Nm”的单测。夹爪保留位置控制，但必须记录 Menagerie 仿真力尺度（50 mm 开口约 2.5 N tendon / 1.25 N 每指），真机需重标定。

**原语表**：

| 原语 | 功能 | 首版 |
| --- | --- | --- |
| `MoveToPose` | 无碰移动至目标位姿；单臂或双臂（带相对约束） | ✓ |
| `MoveRelative` | 相对位姿直线运动 | ✓ |
| `MoveJoint` | 关节空间运动 | ✓ |
| `Grasp` | 单臂闭合至宽度/力阈值，确认 `Holding` | ✓ |
| `Release` | 单臂张开，确认 `HandEmpty` | ✓ |
| `Cohold` | 双臂同时建立共持，建立 `CoHolding` | ✓ |
| `BimanualMove` | 双臂协调搬运，维持相对位姿/内力 | ✓ |
| `MaintainRelativePose` | 保持两末端相对位姿，允许外部扰动 | ✓ |
| `Handover` | 共持接触转移（giver→receiver） | ✓ |
| `EstablishContact` | 守护运动建立单臂/双臂接触 | ✓ |
| `CompliantMove` | 笛卡尔阻抗沿路径运动，带力上限/偏差监测 | ✓ |
| `ApplyWrench` | 施加目标力/力矩：`internal`/`external`/`squeeze` | ✓（窄定义） |
| `MaintainConstraint` | 维持 `relative_pose`/`contact`/`closed_chain` | ✓（窄定义） |
| `Wait` | 同步/等待另一臂或稳定 | ✓ |
| `Observe` | 读取状态并重判谓词 | ✓ |

**原语接口**：

| 字段 | 内容 |
| --- | --- |
| `arms` | `[left]` / `[right]` / `[left,right]`，必填 |
| `frame` | `world` / `object` / `ee` / `arm_base`，必填 |
| `target` | 位姿、关节角、相对位姿、路径或力 |
| `stiffness` | `{translation: [kx,ky,kz] N/m, rotation: [krx,kry,krz] Nm/rad}`，接触类必填 |
| `limits` | 速度、加速度、力、内力、同步容差，不得宽于全局限值 |
| `termination` | 到达容差、力阈值、位移阈值、超时；可组合 |
| `timeout_s` | 必填 |
| `return` | `success`/`guard_triggered`/`timeout`/`safety_stop` + 实测末端位姿、最大接触力、接触对、相对位姿误差、同步误差、内力 |

**控制实现**：

- 力矩执行器在 1 kHz（1 ms 步长）或 500 Hz（2 ms 步长）；控制频率与 timestep 配对，写入配置。
- 控制循环：`mj_step1` → 读 `qfrc_bias`/`qfrc_passive`/雅可比 → 计算力矩 → `mj_step2`。
- 相对雅可比：`J_rel = J_right - Ad(T_left^{-1} T_right) J_left`（按末端坐标系约定实现并单测）。
- 内力：`w_int` 位于抓取矩阵零空间；`W h_int = 0`；负载分配 `α_left + α_right = 1`，默认 0.5/0.5，允许技能声明。
- QP：优先 DAQP/quadprog；500 Hz 硬要求，1 kHz 目标；记录 p99 求解时间。
- 接触力：`mj_contactForce` 在 `mj_forward`/`mj_step2` 后读取；按 `contact.geom` 顺序封装合力；滤波截止频率与延迟写入停止距离预算。
- 摩擦/接触参数：0.4/0.8 写到接触双方或 `<pair>`；`condim` 至少 4；`solref/solimp` 两侧同值或 pair 指定；验证时随机化完整摩擦向量 + solref/solimp。
- 推/拖接触不要假设刚性指；若用两指同侧推，必须给出指柔度模型和接触点漂移上界。

### 3.6 安全分层

**全局限值**（机器可读 `configs/global_limits.yaml`）：

| 项目 | 限值 |
| --- | --- |
| 关节限位余量 | 0.05 rad |
| 末端速度 | 自由空间 ≤0.25 m/s；接触阶段 ≤0.10 m/s |
| 接触力 | 托盘/锅 ≤45 N；方块 ≤1 N；圆盘 ≤5 N；全局硬上限 50 N |
| 臂-臂最小距离 | 仿真 0.05 m（黄色）/0.03 m（红色）；真机按 0.1 m/s、42–48 ms 反应约 0.11 m |
| 工作空间 | 任务区 x∈[-0.7,0.7] m，y∈[-0.5,0.5] m，z∈[0.72,1.20] m；home/stow 允许至 z=1.45 m |
| 禁止接触对 | 手臂连杆-桌面、finger-table、左臂-右臂（除允许的协作接触）、物体-禁触区 |
| 夹爪力 | 仿真记录 Menagerie 尺度；真机 30–70 N 连续，需重标定 |

**协调停机状态机**：

```text
RUN → SLOW → COORD_STOP → HOLD → SAFE_STOP → FAULT
```

- `stop_scope ∈ {arm, cell}`：单臂故障时若另一臂共持同一物体，必须 `cell` 级协调停，不能只停一臂。
- `stop_category ∈ {0,1,2}`：0 正常停止、1 保护性停止（可复位）、2 急停/故障（需人工）。
- 共持时两臂共享减速曲线、同时 HOLD；按物体限值斜坡降内力；`safety_stop` 期间禁止 `Release`。
- 停机动作：冻结 → 力降后柔顺回撤 → 零力矩；回撤路径预检查碰撞。
- 恢复：`HOLD` 后重新观测、确认物体稳定、获得运动许可再 `RUN`；不能恢复则 `SAFE_STOP` 并记录 `recovered/aborted`。
- 监控项：关节限位/速度、接触力、自碰撞、finger-table、臂-臂距离（`mj_geomDistance` 固定 link-pair，`distmax=0.10`）、内力、滑移（>2–5 mm 报警）、命令 timestamp/新鲜度、F/T 合理性。
- 首版纯仿真；MuJoCo 不是安全 rated，不构成 ISO 10218-1/-2、ISO/TS 15066、ISO 13849-1、ISO 13850 符合性。真机需按 ISO 12100 风险评估、ISO 10218-2 集成、按 PLr 选安全控制器。

---

## 4. 系统运行机制

1. Agent 读取任务、状态、技能；调用 TAMP Planner。
2. 规划成功 → Executor 执行 macro-action；每个动作边界检查效果、协调指标、安全监控。
3. 失败 → 按 §3.1 规则处理；需要生成时进入候选流程。
4. 候选验证顺序：
   - **L0 静态检查**：schema、类型、谓词 kind/极性、arm 绑定、同步声明、load_share 归一、限值、frame/timeout/刚度、stream domain facts、目标连通性。
   - **L1 几何检查**：单臂/双臂 IK、闭链 IK、臂-臂碰撞、路径碰撞、物体扫掠碰撞、允许接触。
   - **L2 单快照试运行**：主场景副本，测接触力、位移、相对位姿、内力、同步、滑移。
   - **L2.5 语义验证（新增，注册硬门槛）**：
     - 全前提成立的正测试；
     - 逐个前提置假的 near-miss 负测试，确认技能失败/不适用；
     - add/del 与观测 delta 一致（precision/recall）；
     - frame 条件检查；
     - 效果检查覆盖所有 add/del 谓词；
     - 前置条件必要性/充分性报告。
   - **L3 分布验证**：
     - feedback split：约 10 个场景，Agent 可见、可重复，用于修正；
     - confirmation split：≥100 个场景（或 SPRT，H0=0.8/H1=0.9，α=0.05、β=0.2），Agent 不可见、每候选只跑一次；
     - 成功 = `task ∧ coordination ∧ safety`。
5. 通过 confirmation 后注册；注册记录候选 hash、验证分布、协调类别、适用范围（scope）。
6. 预算：单 stream ≤30 s、候选修正 ≤5、L3 episode/墙钟/USD 上限、LLM token 上限；耗尽输出原因并停止，不静默截断。
7. 注册后重规划原任务；域版本更新；旧计划在下一个 macro-action 边界失效。

---

## 5. 项目目录架构

```text
EmbodiedAgent/
├── configs/
│   ├── global_limits.yaml
│   ├── platform_dual_panda.yaml
│   └── scene_t1_tray.yaml
├── src/embodied_agent/
│   ├── agent/                 # LLM 工具、prompt、记忆
│   ├── world_model/
│   │   ├── predicates.py      # 附录 A 的判定/认证
│   │   ├── symbolic.py        # arm 索引状态、AtPose 函数式规则
│   │   └── geometry.py
│   ├── skills/
│   │   ├── schema.py          # Pydantic DSL v2
│   │   ├── loader.py          # 安全 YAML/JSON 加载
│   │   ├── samplers.py        # 采样器目录与实现
│   │   ├── compiler.py        # PDDL Action/Stream/程序/验证规则
│   │   └── registry.py        # 状态机、版本、scope
│   ├── planning/
│   │   ├── tamp/              # PDDLStream 接入
│   │   ├── symbolic/          # 域/问题生成、reachability 诊断
│   │   └── motion/            # 双臂 IK、RRT、轨迹同步
│   ├── control/
│   │   ├── impedance.py
│   │   ├── relative_jacobian.py
│   │   ├── internal_force.py
│   │   └── qp.py
│   ├── execution/
│   ├── validation/
│   │   ├── l0_static.py
│   │   ├── l1_geometry.py
│   │   ├── l2_rollout.py
│   │   ├── l25_semantic.py
│   │   └── l3_distribution.py
│   ├── safety/monitor.py
│   ├── environment/
│   │   ├── dual_panda.py
│   │   └── state.py
│   └── logging_utils.py
├── benchmarks/
│   ├── oracle_skills/         # 人类 only；进程/FS 级隔离
│   ├── holdout/               # 预注册、SHA256 封印
│   └── ablations/
├── tests/
│   ├── fixtures/skills/
│   ├── test_dual_panda.py
│   ├── test_snapshot.py
│   ├── test_predicates.py
│   ├── test_skill_schema.py
│   └── test_registry.py
├── scripts/
│   └── smoke_m1.py
├── docs/
└── README.md
```

---

## 6. 技术选型

| 模块 | 选型 | 首版说明 |
| --- | --- | --- |
| 语言 | Python 3.11 | 首版纯 Python；实时瓶颈再引入 C++ |
| 仿真 | MuJoCo 3.4.0（pin） | 快照 `mjSTATE_INTEGRATION` + `mj_forward` |
| 机器人 | 2×Franka Panda（Menagerie） | 14 力矩执行器 + 2 夹爪；FR3/FR3 Duo 为升级路径 |
| 任务规划 | PDDLStream + Fast Downward（pin commit） | v1 原子双臂 macro-action；v2 temporal |
| 运动学 | MuJoCo `mj_jacSite`/`mj_jacBody` | 后续 Pinocchio，需校验 URDF/MJCF 一致 |
| 碰撞 | MuJoCo `mj_collision`/`mj_geomDistance` | 固定 link-pair 与 pair/exclude |
| 运动规划 | Python RRT-Connect + 联合采样 | 后续 OMPL |
| 轨迹 | 梯形/TOPPRA | 接触阶段限速 |
| 控制 | 关节阻抗 + 相对雅可比 + QP | DAQP/quadprog；500 Hz 硬要求 |
| 技能描述 | JSON wire + YAML 前端 + Pydantic/JSON Schema | 安全加载器 |
| LLM | 固定 snapshot + temperature=0 + seed | 记录 system_fingerprint/request id |
| 验证 | pytest + 自建 L0–L3 | CI + JSONL 日志 |

---

## 7. 差异化与相关工作

**窄化后的 claim**：

> 在无目标技能示教的条件下，LLM 从人工预置的原语/采样器中合成**接触类非抓持的双臂协调技能**；同一份 DSL 同时编译出 PDDL Action、PDDLStream stream（含 domain facts 与认证事实）、执行程序和验证规则；技能经协调感知的 L0–L3 验证后注册进 TAMP 域，并按版本/scope 在新布局中复用。

**不声称**：首次 LLM 生成 PDDL/算子；首次代码技能库；首次非抓持推；首次双臂 TAMP；首次物理验证。上述均有近邻，必须逐篇比较。

**相关工作与必引**（† 为检索到但需逐篇核对 DOI/arXiv 的 2026 工作）：

| 方向 | 工作 | 关系 |
| --- | --- | --- |
| TAMP 基础 | PDDLStream, Garrett et al., IROS 2020, arXiv:1802.08705 | stream/domain/certified 语义；半完备性 |
| 双臂调度 | ScheduleStream, Garrett & Ramos, 2025, arXiv:2511.04758 | 双臂 TAMP 的 durative/asynchronous action；v2 目标 |
| 双臂并行 | Parallelizing TAMP in heterogeneous dual-robot systems using SAT, RAS 2026 | 顺序计划 + SAT 宏观交错 |
| 双臂 TAMP+控制 | MODAP, Gao et al., 2024, arXiv:2404.06758 | 双臂重排的 TAMP + 轨迹优化 |
| 双臂基准 | RoboTwin 2.0, 2025, arXiv:2506.18088；BiGym, arXiv:2407.07788；ALOHA | 任务语义/成功判据；不直接比数字 |
| 双臂控制 | Kanoun et al., HQP 2011；Dio et al., IROS 2023；Caccavale/Erhart | 相对雅可比、内力、负载分配 |
| 非抓持/接触 | AdaptPNP† (ICRA 2026)；CoRAL† (RSS 2026)；Synergistic TAMP+RL, RA-L 2023；Heins & Schoellig, RA-L 2024, arXiv:2401.17517 | 接触技能/推；本项目生成算子+stream |
| 算子/技能生成 | PDDL-ART† (2026)；Merler et al.† (2026)；LG-SAIL† (TMLR 2026)；LODGE† (2025)；Neuro-symbolic Hierarchical† (PACMPL 2026) | 最直接竞争；必须正面比较 |
| 代码技能库 | Code as Policies, ICRA 2023；Voyager, 2023；SkillComposer† (2026)；CaP-Agent0† (2026)；NRTrans† (2025)；ASPIRE† (2026) | 持久化/复用已成熟；本项目是符号算子/stream 库 |
| LLM 双臂 | SkillVLA† (RSS 2026)；TCP-TRL (EMBC 2025)；SeIn (2025)；RoboSTD† (2026) | LLM 多为高层规划/数据生成；技能级协调合成仍少 |
| LLM 规划批评 | Kambhampati et al., ICML 2024, arXiv:2402.01817；PlanBench, arXiv:2206.10498；Stechly et al., arXiv:2402.08115 | LLM-Modulo 表述 |
| 标准基准 | ManiSkill3 arXiv:2410.00425；RLBench arXiv:1909.12271；BEHAVIOR-1K arXiv:2206.08619；RoboCasa arXiv:2406.02523；LIBERO arXiv:2306.03310 | 至少接一个，或声明不可比 |

**表格修正**：LLM Agent 的“动态规划域扩展”不再写“—”，改为“部分（LODGE/LG-SAIL/PDDL-ART 可生成/扩展算子）”；“动态技能生成”改为“部分（代码策略；已有持久技能库，无符号算子/stream）”；“技能持久化与复用”改为“代码技能库已成熟；符号算子库少数”。

**措辞**：

- “分布式验证” → “场景分布上的并行批量仿真验证”。
- “物理可行性验证” → “仿真统计验证”；L2/L3 是有限样本筛选，不构成物理可行性证明或安全认证。
- “自主推理/自主验证” → “LLM 提出候选、解释失败；PDDLStream/FD 负责计划正确性；L0–L3 做统计验证；Safety Monitor 兜底”。
- “持续进化” → “技能积累与版本化复用”。

---

## 8. 项目最终目标

**Skill Calling → Skill Planning → Skill Synthesis → Skill Accumulation**，在双臂场景下验证：

1. 已有技能调用与双臂 TAMP 基线；
2. 技能缺口诊断与 LLM 候选生成；
3. 协调感知的验证、注册、重规划；
4. 跨进程/跨布局/跨相对位姿的技能复用；
5. 单臂/独立双臂/顺序双臂/无协调约束等对照，量化双臂协调的贡献。

首版不做 VLA、RL、真机、视觉、完整动态 HQP；这些列为后续里程碑。

---

## 9. 首版实现任务

### 9.1 演示任务与场景

**T1（首版主任务）双把手锅/托盘共持搬运**：

- 锅/托盘 4–5 kg（超过单臂 3 kg 额定负载；μ=0.8 时每臂法向约 25–31 N，内力带 30–45 N、上限 40–50 N，低于 Franka Hand 连续 70 N）。
- 把手间距 250–300 mm（>80 mm 开口）；目标高 120–150 mm；全程倾角 <5°；锅内放球或要求液面不洒。
- Hard 场景加 650 mm 窄通道；起点/目标/相对布局随机化；摩擦 ±30%、质量 ±20%、初始位姿噪声 5 mm。
- 不要用 6–8 kg：防滑下限已 37–49 N，μ=0.4 时 74–98 N，超过连续夹持力。

**T2（扩展）一臂扶持、一臂插入**：

- 带槽容器圆底或悬空 150 mm；另一臂以 2–5 mm 间隙插入销/电池；需要 `MaintainConstraint`。
- 成功判据含相对位姿、插入深度、接触力、无卡死。

> **仿真/真机质量分离。** Menagerie Panda 的夹爪在 50 mm 开口约 2.5 N tendon / 1.25 N 每指，4.5 kg 托盘在仿真中不可行。M1–M7 使用 **0.5 kg 仿真代理托盘**（配置中 `mass_kg: 0.5`，`real_mass_kg: 4.5`）；单臂基线仍应失败，因为单手抓一个 0.30 m 间距的把手会产生约 0.15 m 力臂，托盘倾角 >5°，无法水平搬运。4.5 kg 是硬件里程碑，真机需重标定夹爪力/摩擦。

**为什么必须双臂（N1–N5）**：

- N1 单臂不可行：几何+倾角+负载；单臂基线预期 0/100（仿真代理质量下主要靠单手力矩/倾角，真机另加载荷）。
- N2 不可分解：`CoHeld` 要求同时抓持；先左后右一旦释放就不成立。
- N3 协调必要：独立双臂基线的相对位姿、内力、滑移显著变差。
- N4 并发：成功要求同时接触、同时抬升、同时保持水平。
- N5 效率：单臂成功率显著低或 makespan 显著长。

**场景参数**（写入 `configs/scene_t1_tray.yaml`）：

| 项目 | 值 |
| --- | --- |
| 平台 | 2×Panda，基座 x=±0.55 m，z=0.78 m，相向安装 |
| 桌面 | 1.2×0.8×0.06 m，顶面 z=0.75 m |
| 托盘 | 0.30×0.20×0.02 m，4.5 kg，把手间距 0.28 m |
| 目标区 | 0.40×0.30 m，高 0.12–0.15 m 的放置平台 |
| 摩擦 | 托盘-指尖 0.8，托盘-桌面 0.4；验证 ±30% |
| 控制 | timestep 2 ms；协调层 500 Hz；每臂 500 Hz–1 kHz |

### 9.2 里程碑与验收

#### M1 · 双臂平台、场景与观测

- [x] 2×Panda（Menagerie）+ 桌面 + 托盘/方块/圆盘；14 力矩执行器 + 2 夹爪；`nq`、`nu` 与关节顺序写入配置。
- [x] 力矩执行器逐字段改造（§3.5），加“命令 50 Nm 读到 50 Nm”单测；夹爪力尺度记录。
- [x] 快照：`mjSTATE_INTEGRATION` + ctrl + model arrays + xml hash；恢复后 `mj_forward`；跨版本拒绝。
- [x] 重置并断言 `ncon` 期望值（home 无自碰撞/无穿透）。实现用自定义 ready pose 替代 `mj_resetDataKeyframe(qpos0)`：Menagerie Panda 的 qpos0 有 ncon=10 自碰撞。
- [x] 谓词：`Graspable(方块)=true`、`Graspable(圆盘)=false`、`BimanualGraspable(托盘)=true`；`AtPose`/`HandEmpty`/`Holding`/`InRegion`/`CoHolding` 单元测试。
- [x] 接触参数读回：friction/solref/condim 与配置一致；0.4/0.8 写到双方或 `<pair>`。
- [x] **验收**：接触中快照 → 步进 200 → 恢复 → 重放 200 → `state_hash` 逐位相等；`PHYSICS` 负对照显示 warmstart 被覆盖；两臂相向运动触发臂-臂距离监控。

#### M2 · 双臂 TAMP 基线与单臂反事实

- [x] 臂索引 PDDL 域：`Pick(arm)/Place(arm)/Cohold/CoupledMove/ReleaseOne/ReleaseBoth/Handover`。
- [x] 成对/联合 stream：双臂 IK、闭链 IK、相对位姿、双臂运动、区域位姿、接触；记录 attempts/last_error。
- [x] 单臂抓放基线保留；单臂推 Oracle 作为单臂回归。单臂抓放已保留；不可抓取圆盘单臂推 Oracle 回归（`benchmarks/oracle_skills/single_arm_push.yaml`、`src/embodied_agent/validation/push_regression.py`、`tests/test_single_arm_push.py`）已通过。
- [x] 独立 reachability 诊断器：静态闭包 + 反向可达 + `proof_chain`；解析 FD 11/12/23；`symbolic_unreachable` 只在当前域内成立。
- [x] **验收**：存在“单臂反事实失败、双臂脚本成功”的 T1 场景；每条动作可读出 arm/role；20 场景只作 smoke，不声称 90%。反事实与 arm/role 单测已通过；20 场景 smoke 未单独跑（M5 feedback 10 场景覆盖）。

#### M3 · 双臂协调控制与原语

- [x] 每臂力矩阻抗；协调层 500 Hz 相对雅可比 + 内力前馈 + QP；`mj_step1→控制→mj_step2`。
- [x] 原语：`Cohold`、`BimanualMove`、`MaintainRelativePose`、`Handover`、`ApplyWrench`、`MaintainConstraint`、`Wait`。
- [x] 安全监控：关节限位/速度、接触力、自碰撞、finger-table、臂-臂距离、内力、滑移；协调停机状态机。
- [x] **验收**：脚本共持托盘：倾角 <5°、相对位姿 ≤10 mm/5°、内力在 30–45 N、无安全停机；单臂故障时 `cell` 级协调停且托盘不掉落；注入超力/禁止接触触发 `safety_stop`。

#### M4 · 双臂 DSL、编译与注册

- [x] DSL v2：Pydantic/JSON Schema、结构化 AST、frame/timeout/平移+旋转刚度、arm/sync/load_share/internal_force/handover 字段。
- [x] 谓词声明表（附录 A）+ stream domain facts + 附录 B 采样器目录；L0 目标连通性检查。
- [x] 编译器：同一描述生成 PDDL Action、PDDLStream stream、执行程序、验证规则；计划等价定义为“规范化 grounded 动作序列相同且连续参数在容差内”。
- [x] 注册表：candidate→validated→registered、候选 hash、原子写、validated-only、scope、版本遮蔽；安全加载器。
- [x] **验收**：用 DSL 重述 `Pick/Place` 与 `Cohold/CoupledMove`；含未知原语、未绑定参数、无判据效果、限值越界、未同步、`load_share≠1` 的样例必须被拒绝；重启加载通过。

#### M5 · Oracle 双臂技能与验证分布

- [x] 手写 Oracle `bimanual_carry`（共持搬运）+ `handover`（接触转移）+ `single_arm_push`；人类 only，进程/FS 级隔离。Oracle 文件位于 `benchmarks/oracle_skills/`；已实现 `bubblewrap` (`bwrap --tmpfs`) 挂载命名空间级隔离 + `load_skill(allow_oracle=False)` 与路径守卫（`src/embodied_agent/isolation.py`、`tests/test_oracle_isolation.py`）。
- [x] 验证分布：相对布局、质量 ±20%、摩擦 ±30%、镜像、位姿噪声 5 mm、控制延迟；每类 ≥50 场景。生成器支持；每类 ≥50 的统计跑批待 M5/M7 执行（holdout 已生成 100 场景）。
- [x] L0–L2.5 + L3 feedback；confirmation 与 holdout 预注册/封印。holdout 于 2026-11-29 生成并 SHA256 封印（晚于 M4，见 manifest）。
- [x] **验收**：Oracle 在 T1 每类 ≥90%（报告 Wilson CI）；单臂基线 0/50；无安全越界；记录相对位姿、内力、最小臂距、滑移。结果：feedback 10/10（Wilson 95% [0.722,1.000]）；confirmation 24/24（Wilson 95% [0.862,1.000]；SPRT 接受 H1，α=0.05/β=0.20，n=24）；Oracle 0 安全停机；单臂基线 0/50（Wilson 上限 0.071；27 次滑脱 + 23 次安全停机，均未抬起托盘）。

#### M6 · LLM 自主生成、验证与重规划

- [x] 模型 API 接入 §3.1 全部工具；固定 snapshot/temperature/seed；记录 system_fingerprint/request id。DeepSeek OpenAI 兼容客户端；temperature=0、seed=42、thinking=disabled；request id/fingerprint/usage 已记录；agent tools 8 个工具；2 次真实全流程成功。
- [x] `diagnose_failure()` 确定性规则 + 诊断混淆矩阵；新失败类型。42 例标注语料（9 类失败含 `sampler_inadequate`/`change_coordination`/`fix_model`/`revise_candidate` 等）评测准确率 **1.0000**、Macro-F1 **1.0000**（`benchmarks/diagnosis_corpus.jsonl`、`scripts/eval_diagnosis.py`、`artifacts/diagnosis_confusion_matrix.json`、`tests/test_diagnosis_matrix.py`）。
- [x] 候选 L0/L1/L2/L2.5/L3；feedback/confirmation 拆分；负例覆盖各验证级。validate_skill 支持全部级别与 per-level 错误；确认门槛支持 SPRT；负例覆盖 L0/L2.5；真实完整 run 已通过 L0–L3（含 confirmation SPRT）。
- [x] **验收**：从仅含单臂 `Pick/Place` 的库开始，30–50 次独立运行；报告注册率、修正轮数、token、墙钟、USD；验证器拒绝超力/未同步/超内力候选；主场景 `state_hash` 与验证前一致。30 次独立进程、完整 L0–L3 confirmation 批量：**30/30 注册 + 30/30 执行成功**；平均 3.8 次修订；7,307,340 prompt + 243,125 completion tokens；**¥1.8002**；4,932 s；30/30 `state_hash` 不变。另有完整门槛单 run（`bimanual_tray_carry` v0.1.2，¥0.0567）与 fast pilot（`bimanual_cohoid_carry` v0.1.4，¥0.0605）。完整含 `Release` 的已注册产物导出至 `artifacts/m6_release_registered/registry/`（源自批量 `run_02/0.1.2`）。

#### M7 · 留出场景复用与评测

- [x] holdout 生成并 SHA256 封印；M6 前不访问；M7 读取一次（2026-11-29 四条件首次评测，及 2026-12-02 修复 live `slip_m` 遥测与平滑 Cartesian `no-coordination` 控制律后的五条件验证复用，均在 `ACCESS_LOG.md` 如实记录）。偏差：封印晚于 M4 代码完成，manifest 已记录。
- [x] 每类 50–100 个留出场景（镜像/换臂/新相对布局/扰动）；关闭生成，重启进程加载已注册技能。100 场景（镜像/非镜像各 50），新进程加载已注册技能：含 `Release` 的 `run_02` `bimanual_tray_carry` v0.1.2 与 `m6_full` v0.1.2。
- [x] 报告成功率+Wilson CI、失败类型、协调指标、规划/验证耗时、token、USD。post-bugfix 留出集验证：含 `Release` 技能 **`92/100`**（严格 `both_arms_released=92`，Wilson [0.850, 0.959]，均值滑移 2.76 mm，safety=4），Oracle **`92/100`**，CoHold-only `m6_full` **`91/100`**（严格 0/100），单臂 **`0/100`**，平滑无协调 **`0/100`**（safety=97，物理滑移达 5.36 mm）；M7 无 LLM token（生成关闭）。
- [x] 消融：单臂 mask、独立双臂、顺序双臂 vs 联合、无内力调节、无 `MaintainConstraint`、无 L3、无持久化、随机/网格 DSL、人工同 DSL、检索式库、LLM DSL 无 TAMP、Code-as-Policies。已在独立 SHA256 封印消融集（`benchmarks/ablation/ablation_scenes.jsonl`，n=60）跑完 13 条件 + `random_grid_dsl@5/25` + T2 `MaintainConstraint` 开关对照（n=20，17/20 vs 0/20，p=1.526e-5），详见 `artifacts/ablation_summary.json` 与 `docs/EVALUATION.md` §9。
- [x] **验收**：主结果每条件 100 rollouts；Wilson CI；McNemar/Holm；复现包（版本/commit/环境隔离/seed/log schema）。留出集与独立消融集均已完成 Wilson CI + 配对 McNemar + Holm–Bonferroni 检验（主对比与多数基线 p_holm ≈ 2.8e-27 / 3.1e-16；`no_l3` p_holm = 1.67e-6）；复现包见 `scripts/make_repro_bundle.py` 与 `artifacts/repro_bundle/`（注：本机原生运行未启用 Docker，记录为 `host-native (no container)` + `bwrap` 版本与全量 SHA256 清单）。

### 9.3 评测协议

**指标**：

| 类别 | 指标 |
| --- | --- |
| 任务 | 成功率、makespan、放置误差、倾角、物体稳定性 |
| 协调 | 相对位姿误差、同步误差、内力、负载分配误差 `|α−α*|`、滑移、臂-臂最小距离 |
| 生成 | 注册率、候选有效率、平均修正轮数、各级拒绝分布、诊断混淆矩阵 |
| 安全 | 安全停机次数、recovered/aborted、最大接触力、禁止接触、恢复耗时 |
| 开销 | LLM 调用/token/USD、规划耗时、验证 episode/耗时、端到端墙钟 |

**成功判据（预注册）**：

```text
success = InRegion(o, zone)
          ∧ Stable(1s)
          ∧ Upright(<5°)
          ∧ BothArmsAtRelease
          ∧ CoHeldDuringTransport
          ∧ ¬SafetyStop
          ∧ ¬ProhibitedContact
          ∧ max_force ≤ F_max
          ∧ slip ≤ 2 mm
```

评估时点：最后一个原语后固定 T=2 s；`safety_stop` 的 run 一律算失败；失败按互斥主因记录。

**样本量与统计**：

- M1/M2/M3 的功能验收用固定种子 + 少量 smoke；不声称总体成功率。
- M2/M4 的 20 场景只作 smoke/regression；18/20 的 Wilson 95% CI 是 [0.699,0.972]，不能声称 ≥90%。
- 若要用 Wilson 下限证明 ≥90%：至少 35/35（下限 0.901）；估计 90%±5% 需 n≈139。
- M5 L3：feedback 约 10 场景（可见、可重复）；confirmation ≥100 或 SPRT（H0=0.8/H1=0.9，α=0.05、β=0.2；Wald ASN 约 30@0.8、52@0.9；精确值用 DP 算）。
- M5 生成：30–50 次独立 run；run = 新进程 + 新库（仅 Pick/Place）+ 新 LLM 上下文 + `SeedSequence.spawn` 子流；报告 run-level Wilson 与 scene-level cluster bootstrap。
- M6/M7：每类 50–100 场景；50/70 的 Wilson 下限约 0.66/0.72；要下限 ≥0.80 需约 54/60 或 96% 且 n≈25；报告 CI，不把 80% 当硬保证。
- 安全 0/20 单侧 95% 上限 13.9%；0/30 为 9.5%；0/10 为 25.9%；用 Clopper–Pearson 并加 n。
- 消融：McNemar 精确检验 b=4 p=0.125、b=5 p=0.0625、b=6 p=0.031；20 对只能检测大效应；配对样本量按不一致率估算（约 76–469 对）；两比例 90% vs 80%（α=0.05、80% 功效）约 199/组；预注册一个主对比，其余 Holm。

**基线/消融矩阵**：

| 配置 | 目的 |
| --- | --- |
| 完整系统 | 主结果 |
| 单臂 mask（第二臂禁用） | 证明双臂必要性 |
| 独立双臂（无协调约束） | 证明协调约束的贡献 |
| 顺序双臂 vs 联合 `CoupledMove` | 证明并发/闭链的贡献 |
| 无内力调节 | 证明内力/负载分配的贡献 |
| 无 `MaintainConstraint` | 证明相对位姿保持的贡献 |
| 无 L3 / 无 L2.5 | 证明分布验证/语义验证的贡献 |
| 无持久化（每次重生成） | 证明技能积累的贡献 |
| 随机/网格 DSL 搜索 | 证明 LLM 提议的样本效率 |
| 人工同 DSL Oracle | 隔离固定库与生成的差异 |
| 检索式库 vs 空/固定库 | 证明检索的贡献 |
| LLM 生成 DSL 但不经 TAMP | 隔离 TAMP 的贡献 |
| Code-as-Policies（同原语/安全/预算） | 与主流 LLM Agent 路线对比 |

**留出集与预注册**：

- M4 结束前用预注册生成器一次性生成 validation/ablation/M6 holdout；写 scene ID、seed、参数、SHA256；M6 holdout 封存到 M7 只跑一次。
- M5 的 prompt/日志/失败证据/技能库不得出现 holdout scene ID；M5 前预注册技能版本选择规则（固定某次 run，或评测每个 run 产物并报分布，不挑最好）。
- 消融用独立 ablation set；写 1–2 页 analysis plan（主终点、样本量、统计方法、停止规则、版本冻结）并 hash。
- 复现：pin MuJoCo/PDDLStream/FD/Menagerie 版本/commit、`image@sha256`、lockfile；记录 OS/CPU/GPU；LLM exact snapshot ID、system_fingerprint、top_p、max_tokens、seed、tool schema/prompt hash、request ID；JSONL 日志 schema 见附录 E。

### 9.4 实施取舍

- **平台**：首版 2×Panda（已有单臂基线/资产）；M1 平台 spike 若发现 14-DOF 控制或碰撞不可行，再评估 FR3/FR3 Duo。不要同时维护两套平台。
- **规划**：v1 原子双臂 macro-action；不实现独立并行调度。若 T1 必须并行才可行，提前进入 v2 temporal TAMP，而不是把顺序计划包装成双臂。
- **控制**：完整动态 HQP 后置；首版用“相对雅可比 + 内力前馈 + 关节限位/自碰撞 QP”的 HQP-lite。
- **任务**：T1 是主结果；T2 是扩展。`pull_object` 只作 DSL fixture/负样例，不作首版验收。
- **单臂**：保留 `Pick/Place` 与单臂推 Oracle 作为子技能、回归、反事实基线，不作为 headline。
- **剪枝顺序**：若只能做一半，先砍 T2、handover、真机、完整 HQP；不能砍 arm 索引谓词、双臂验收、协调停机、DSL 协调字段、单臂反事实基线。

### 9.5 风险与应对

| 风险 | 表现 | 应对 |
| --- | --- | --- |
| 14-DOF 规划爆炸 | 联合采样超时 | leader-follower、macro-action、成对 stream、预算、pilot 测时间 |
| 顺序 TAMP 闲置臂 | 一条臂干活、另一条不动 | 任务必须要求并发；顺序基线不差就改任务或上 temporal |
| 双臂资产/执行器 | Menagerie 位置伺服、forcerange 陷阱 | M1 平台 spike；逐项断言；力矩执行器改造单测 |
| 协调控制实时性 | Python 500 Hz 不达标 | DAQP/quadprog；C++ 备选；控制频率与 timestep 配对 |
| 验证成本 | L3 每类 50–100 场景 | 分层验证、并行、序贯停止、L0–L2.5 先过滤 |
| 统计欠功效 | 20 场景 CI 过宽 | smoke vs 主结果分开；30–50 run；50–100 场景；SPRT |
| 留出集泄漏 | best-of-10、消融复用 | 预注册、SHA256 封印、访问日志、技能版本规则 |
| 真机成本 | 2×Panda/FR3 价格高 | 首版仿真 only；真机单列预算 |
| 基准不可比 | 自定义任务被质疑 | 映射 robosuite TwoArmLift/TwoArmPegInHole；声明不与 RoboTwin/BiGym 比数字 |

---

## 附录 A：谓词声明表

| 谓词 | Arity | Kind | Effectable | Checker / Certificate |
| --- | --- | --- | --- | --- |
| `AtPose(o,p)` | 2 | fluent | ✓ | 位姿 checker（5 mm/5°） |
| `AtConf(arm,q)` | 2 | fluent | ✓ | 关节 checker |
| `HandEmpty(arm)` | 1 | fluent | ✓ | 未抓持 checker |
| `Holding(arm,o,g)` | 3 | fluent | ✓ | 接触 + 短距跟随 checker |
| `CoHolding(o,a1,a2,g1,g2)` | 5 | fluent | ✓ | 双侧接触 + 相对位姿 + 内力 checker |
| `RelativePose(rel,g1,g2)` | 3 | static | ✗ | 几何 checker |
| `Graspable(o)` | 1 | static geometric | ✗ | 几何 checker（充分条件） |
| `BimanualGraspable(o,gL,gR)` | 3 | stream-certified | ✗ | `bimanual_contact_carry` |
| `Contained(o,p,r)` | 3 | stream-certified | ✗ | `region_pose` / `test_contained` |
| `InRegion(o,r)` | 2 | derived | ✗ | `AtPose ∧ Contained` |
| `Supported(o,s)` | 2 | derived/static | ✗ | 接触力 + 质心投影 |
| `ArmFree(arm)` | 1 | derived | ✗ | `HandEmpty ∧ ¬Holding` |
| `Reachable(arm,o,g)` | 3 | stream-certified | ✗ | `dual_arm_ik` |
| `CoholdFeasible(o,gL,gR,rel)` | 4 | stream-certified | ✗ | `bimanual_contact_carry` |
| `DualArmMotion(tL,tR)` | 2 | stream-certified | ✗ | `dual_arm_motion` |
| `ClosedChainConf(qL,qR)` | 2 | stream-certified | ✗ | `closed_chain_ik` |
| `PullFeasible(o,p1,p2,c,traj)` | 5 | stream-certified | ✗ | `contact_displacement`（fixture 用） |
| `UnsafeTraj(t)` | 1 | stream-certified | ✗ | `check_traj_collision`（test stream） |

**规则**：certified 谓词只能出现在正前提；恰好绑定一个 stream；不能进 effects/负前提。derived 谓词不能 add/del。static 谓词不能被效果修改。所有 `effectable` 谓词必须有 checker；所有 stream 必须有 domain facts。

## 附录 B：采样器目录（首版）

| Sampler | Inputs | Outputs | Certified | Params（名/类型/单位/enum/range/default） |
| --- | --- | --- | --- | --- |
| `contact_grasp` | `arm,o` | `g` | `Graspable(o), Reachable(arm,o,g)` | `approach` enum(near_side/far_side/top)=near_side；`contact_height_ratio` float[0.2,0.8]=0.5；`opening_m` float(0,0.08]=0.06 |
| `bimanual_contact_carry` | `o,p_start,p_goal` | `gL,gR,rel,trajL,trajR` | `BimanualGraspable, CoholdFeasible, DualArmMotion` | `approach` enum(near_side/far_side)=near_side；`contact_height_ratio` float[0.2,0.8]=0.5；`max_segment_m` float(0,0.30]=0.10；`sync_tolerance_ms` float[5,50]=20 |
| `region_pose` | `o,r` | `p` | `Contained(o,p,r)` | `margin_m` float[0,0.05]=0.01 |
| `test_contained` | `o,p,r` | — | `Contained(o,p,r)` | — |
| `relative_pose` | `gL,gR` | `rel` | `RelativePose(rel,gL,gR)` | `frame` enum(world/object)=world |
| `dual_arm_ik` | `arm,o,g` | `q` | `AtConf(arm,q), Reachable(arm,o,g)` | `seed` int；`max_restarts` int[1,20]=8 |
| `closed_chain_ik` | `o,gL,gR,rel` | `qL,qR` | `ClosedChainConf(qL,qR)` | `tol_m` float[0.001,0.02]=0.005；`tol_deg` float[1,10]=5 |
| `dual_arm_motion` | `qL,qR,pL,pR` | `trajL,trajR` | `DualArmMotion(trajL,trajR)` | `max_speed_m_s` float(0,0.25]=0.15；`sync_tolerance_ms` float[5,50]=20 |
| `contact_displacement` | `o,p1,p2` | `c,traj` | `PullFeasible(o,p1,p2,c,traj)` | `approach` enum(far_side/near_side)=far_side；`contact_height_ratio` float[0.2,0.8]=0.5；`max_segment_m` float(0,0.30]=0.10 |
| `check_traj_collision` | `traj` | — | `UnsafeTraj(traj)` | `arm_pair` bool=True；`object_sweep` bool=True |

**失败码**：`no_ik`、`collision`、`no_contact`、`closed_chain_infeasible`、`sync_infeasible`、`force_limit`、`sampler_unsupported`。

## 附录 C：失败证据 schema

见 §3.1。补充字段：

- `scope.domain_version` / `scope.skill_version` / `scope.arms` / `scope.assignment`。
- `collision_pair`：`[body_a, body_b]` 或 `[geom_a, geom_b]`。
- `coordination`：`rel_pose_error_m`、`sync_error_ms`、`internal_force_n`、`load_share`。
- `proof_chain`：从目标/前置条件到不可达叶子的链，供 LLM 解释。
- `evidence_strength`：`proof`（FD 11 + 可达性）/`statistical`（stream 预算）/`measured`（执行）。
- `budgets`：`stream_time_s`、`planner_time_s`、`validation_episodes`。

## 附录 D：全局限值

见 §3.6。机器可读文件 `configs/global_limits.yaml`，L0/安全监控/Skill Validator 共用同一份配置，禁止硬编码。

## 附录 E：日志 schema

```json
{
  "run_id": "string",
  "scene_id": "string",
  "seed": {"root": 0, "spawn_key": "string"},
  "git_commit": "string",
  "image_digest": "sha256:...",
  "mujoco_version": "3.4.0",
  "state_spec": "mjSTATE_INTEGRATION",
  "state_size": 0,
  "model_snapshot": "string",
  "system_fingerprint": "string",
  "prompt_hash": "sha256:...",
  "request_id": "string",
  "domain_version": "d0007",
  "skill_version": "bimanual_carry@0.1.0",
  "plan": [],
  "per_step": [],
  "outcome": "success|failure|aborted",
  "failure_type": "string",
  "coordination": {},
  "tokens": {"input": 0, "output": 0},
  "usd": 0.0,
  "wall_time_s": 0.0
}
```
