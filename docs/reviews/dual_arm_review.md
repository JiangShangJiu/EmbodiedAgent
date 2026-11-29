# 双臂版修订建议

## 一、结论：做双臂，按 B-lite 做

直接回答：这是范围变更，不是可选扩展。TASKS.md 现有文字只能推出“单臂 v1、双臂 M7+”，不满足要求。三条路线：

| 路线 | 做法 | 成本 | 风险 | 论文贡献 |
| --- | --- | --- | --- | --- |
| A 扩展 | 保留单臂 v1，双臂放 M7+ | 最低 | 低 | 无；M5/M6 后补双臂要返工谓词、DSL、验证与统计 |
| B 替换（推荐 B-lite） | M1 起双臂；双臂替换平台、主场景、核心验收；单臂降为子技能/回归/调试 | 平台控制 1.5–2×，规划验证 2–3×，总工期 1.5–2× | 14-DOF 规划、资产缺失、顺序 TAMP 闲置臂、方差大 | 只有把“协调”写成被合成/验证/复用的对象才成立 |
| C 其他复杂度 | 杂乱、铰接、工具、长程替代双臂 | 单位成本最低 | 低 | 强化现有单臂 novelty，但不满足本次要求 |

推荐 B-lite：A 不满足用户；C 回答的是“场景太简单”而不是“要双臂”；B 全替换会丢掉可复用的单臂抓放、推 Oracle 与回归基线。B-lite 的硬判据：M1–M7 每条核心验收都必须有第二条臂参与，单臂只出现在回归和反事实基线里。

B 不是把“Panda”改成“两台 Panda”。§3.2 谓词、§3.3 DSL、§3.4 stream 与计划语义、§3.5 原语、§3.6 安全、§4 L0–L3、§9.2 验收、§9.3 指标都要改，是域版本的破坏性变更。成本依据 A1/A4：平台与控制 1.5–2×，规划与验证 2–3×，总工期 1.5–2×。

## 二、为什么当前文档还不是双臂系统

> §3.2 L96：“首版为单臂，省略手臂参数，双臂阶段再引入。”
> §8 L370：“VLA、强化学习与完整双臂 HQP 留待后续扩展。”
> §9 L374：“建议在 MuJoCo 中使用单臂 Franka Panda，先打通一条桌面操作链路。”
> §9.4 L474：“感知与控制建议从单臂仿真起步。”

再加三条结构性证据：§3.5 L202 把 `ApplyWrench`/`MaintainConstraint`“推迟到双臂 / HQP 阶段”；§3.6 L238 的全局限值全是单臂标量；M1 只加载一台 Panda，M2 验收是单臂抓放与 `Graspable(disk)` 缺口。结论：M1–M6 全部通过也只能证明单臂系统，双臂没有验收合同。

更糟的是 §9.1 的圆盘缺口依赖“单夹爪开口 80 mm < 圆盘 110 mm”；两臂可从两侧夹住或双推 0.3 kg 圆盘（A1 与 A2 结论相反，恰好说明文档缺 `BimanualGraspable` 定义），“唯一解法”在双臂下不再唯一。

## 三、双臂版必须改的 10 件事

1. **范围决策（critical）**。原文 §3.2/§8/§9.4 把单臂写成首版承诺。改法：开头加“修订说明：首版改为双臂（B-lite）”，删除“双臂阶段再引入”；§8 技术主线加 Bimanual Coordination；§9.4 把“从单臂仿真起步”改为“单臂控制 bring-up 仅作调试”。

2. **双臂主场景与验收（critical）**。原文 M2 要求 `unsatisfied` 包含 `Graspable(disk)`；但双臂夹持/双推圆盘可行，缺口不再唯一，验收会变成“人为排除双臂解法”的伪命题。改法：主场景换成 T1（双把手锅/托盘共持）；圆盘降为单臂回归，并附单臂反事实（mask 第二臂）失败证据；新增 `BimanualRequired(o)`、`CoHeld`、`BimanualGraspable(o,gL,gR)`。

3. **符号状态 arm 参数化（critical）**。原文 §3.2 省略手臂参数。问题：`HandEmpty()` 是全局事实，左臂持物后右臂永远无法 `Pick`；`Holding(box,g)` 不区分持握者，无法表达共持与 handover；`AtConf(q0)` 只有 7-DOF。改法：`arm ::= left | right`；`AtConf(arm,q)`、`HandEmpty(arm)`、`ArmFree(arm)`、`Holding(arm,o,g)`、`CoHolding(o,a1,a2,g1,g2)`、`RelativePose`、`CanReach(arm,o,g)`；不变式：每臂最多持一个物体，两臂同持仅当 `CoHolding` 且必须由显式 `Cohold` 建立；共持判据改为相对位姿+双侧接触力，不做“抬起 2 cm”。

4. **TAMP 计划语义（critical）**。原文 §3.4 选 PDDLStream+Fast Downward，§3.3 的 `execution` 是扁平序列。问题：PDDLStream 的计划是动作实例有限序列，FD 不支持 durative action；共持、交接、同步搬运只能拆成先后动作，闭链与同步语义丢失。改法：二选一——(a) 原子双臂 macro-action（`Cohold/Handover/CoupledMove/ReleaseOne`），动作内部由成对 stream 认证两臂同时可行，明确“独立动作并行”不在首版；(b) 改 temporal TAMP（ScheduleStream/TFD）。运动层明确 14-DOF 联合规划或“每臂轨迹+同步时间参数化+traj-traj 碰撞”；搜索控制加 `CanReach/Coholdable` 静态剪枝、unordered pair、macro 深度预算。

5. **控制层（critical）**。原文 §3.5 把 `ApplyWrench`/`MaintainConstraint` 推迟。问题：两个独立阻抗回路在闭链中互相打架；共持的相对位姿与内力无法在 500 Hz 回路约束。改法：三层——TAMP/执行器 1–10 Hz；协调层 500 Hz（相对雅可比任务、内力前馈、关节限位/自碰撞 QP）；每臂力矩阻抗 500 Hz–1 kHz。`MaintainConstraint` 移入首版并窄定义 `{relative_pose|contact|closed_chain}`，`ApplyWrench` 定义为 `{internal|external|squeeze}`；闭链内力用抓取矩阵零空间（`W h_int=0`）；完整动态 HQP 仍可后置。

6. **安全（critical）**。原文 §3.6：“任一越界立即停机”。问题：共持时切断一臂、另一臂继续，会施加差动 wrench，可能撕裂或掉落；交接时松手会掉件；且没有臂-臂距离、共享区、内力、滑移、命令新鲜度。改法：状态机 `RUN→SLOW→COORD_STOP→HOLD/SAFE_STOP→FAULT`，输出 `stop_scope∈{arm,cell}`、`stop_category∈{0,1,2}`；共持时两臂共享减速曲线、同时 HOLD、按物体限值斜坡降内力；`safety_stop` 期间禁止 `Release`；新增 `mj_geomDistance` 固定 link-pair 监控、物体内力、滑移 >2–5 mm、共享区令牌、命令 timestamp；写非认证声明。

7. **DSL 与编译器（high）**。原文 §3.3 的 `pull_object` 参数只有 `o,p1,p2,c,traj`，`validation.effect` 只查 `AtPose`；M3 静态检查无 arm。问题：LLM 无法表达角色、同步、相对位姿、内力、负载分配与 handover，只能拼两个单臂技能。改法：DSL 加 `arms/role/sync/phases/T_rel/internal_force/load_share/handover_mode`；stream 成对输出 `g1,g2,q1,q2,traj1,traj2` 与 `CoholdFeasible/HandoverFeasible/DualArmMotion`；L0 加 `arms_bound`、`sync_declared`、`load_share_sums_to_one`、`internal_force_within_global`、`role_giver_ne_receiver`；注册表加 `schema_version`、`arm_requirement`、`coordination_scope`、`domain_mode`，旧单臂技能只允许 `single_arm_debug` 且显式 `arm=left`。

8. **验证 L0–L3（high）**。原文 §4：L0 查语法/类型/限值，L1 查逆解/路径/扫掠碰撞，L2 测接触力/位移/效果，L3 只随机化起点/目标/摩擦/质量/位姿噪声。问题：全按单臂定义；成功只看最终效果，允许“掉地上再推入区”。改法：L0 加协调静态检查；L1 加双臂 IK、闭链 IK、`arm-arm`/`config-traj`/`traj-traj` 碰撞、成对抓取；L2 快照含两臂与物体，测相对位姿（5 mm/2°）、内力带、同步（≤20 ms）、滑移；L3 加基座变换、相对布局、镜像、控制延迟，按协调类别分层（每类≥20–25 场景）；成功改为 `task ∧ coordination ∧ safety`。

9. **失败证据（high）**。原文 §3.1 只有五类，`failed_streams` 无 arm。问题：分配错误、双臂碰撞、协调不可行、调度死锁全被压成 `symbolic_unreachable`，M5 会为不存在的技能缺口生成技能。改法：加 `allocation_infeasible`、`coordination_infeasible`、`dual_arm_motion_infeasible`、`schedule_deadlock`、`coordination_violation`、`arm_conflict`、`handover_drop`；字段加 `arms`、`assignment`、`collision_pair`、`coordination{rel_pose_error,sync_error,internal_force,load_share}`、`evidence_strength`；规则：分配失败先换臂，碰撞不判技能缺口，协调失败需穷举臂对后复现才进入生成。

10. **平台/执行器/实时性/快照（high）**。原文 §6：“首版单臂 Panda（Menagerie），手臂改为力矩执行器”。问题：Menagerie FR3 Duo 是 14 个位置执行器、`with hand:=false`、无桌子；ALOHA 是 2×ViperX 6-DOF 位置执行器；2×Panda 要自组 MJCF。Panda 的 87/87/87/87/12/12/12 Nm 上限写在 default class 里，把 `<general>` 换成 `<motor>` 会把腕部 12 Nm 放宽到 87，去掉 class 则无限制，两者都能编译通过。1 kHz 在 Python+14 DOF 下也不默认成立（OSQP p99 1.31 ms，DAQP 0.054 ms）。改法：M1 前做平台 spike，优先 FR3 Duo+2×Franka Hand+自建桌+14 力矩执行器并逐项核对力矩上限，2×Panda 备选；相邻连杆显式加 `<pair>`、底座/桌面加 `<exclude>`；500 Hz 写成硬要求、1 kHz 为目标，且与 timestep 配对（500 Hz↔2 ms）；QP 用 DAQP/quadprog；快照用 `mjSTATE_INTEGRATION` 加控制器状态并定义 `state_hash`。

## 四、双臂版里程碑 M1–M7

| 里程碑 | 目标 | 依赖 | 验收（可勾选） |
| --- | --- | --- | --- |
| M1 平台与场景 | 2×FR3（或 FR3 Duo）+2×Franka Hand+1.2×0.8×0.75 m 桌；14 力矩执行器；nq=18、nu=16；臂索引谓词、快照、自碰撞 | — | [ ] 重置逐元素一致；[ ] `Graspable(disk)=false` 且 `BimanualGraspable(tray)=true`；[ ] forcerange 逐项断言；[ ] 两臂相向运动触发距离监控 |
| M2 双臂 TAMP 基线 | 臂索引 PDDLStream+FD；`Pick(arm)/Place(arm)/Cohold/CoupledMove`；成对/联合 stream；记录臂分配 | M1 | [ ] 存在单臂反事实失败、双臂脚本成功的任务；[ ] 每条动作可读出 arm 与角色 |
| M3 协调控制与原语 | 关节/笛卡尔阻抗、`Cohold/BimanualMove/MaintainRelativePose/Handover/Wait`、臂-臂碰撞、协调安全监控 | M2 | [ ] 脚本共持托盘：倾角 <5°、相对位姿 10 mm/5°、内力在带内、无安全停机；[ ] 单臂故障时协调停且不掉落 |
| M4 DSL/编译/注册 | 协调字段、成对 stream、PDDL+执行+验证编译、`coordination_scope` 注册 | M3 | [ ] 编译/重载/镜像通过；[ ] 拒绝未同步、超内力、`load_share≠1` 的候选；[ ] 单臂旧技能显式迁移或拒绝 |
| M5 Oracle 双臂技能 | 手写 bimanual carry + handover；分布含相对布局、质量±20%、摩擦±30%、镜像；每类 50 场景 | M4 | [ ] Oracle ≥90% 且无安全越界；[ ] 单臂基线 0/50；[ ] 记录相对位姿、内力、最小臂距 |
| M6 LLM 双臂生成 | 双臂失败类型、L0–L3 协调检查、30–50 次独立运行 | M5 | [ ] 报告注册率、修正轮数、token、墙钟；[ ] 验证器拒绝超力/未同步候选；[ ] 主场景 `state_hash` 不变 |
| M7 复用与评测 | 50–100 组/类留出（镜像/换臂/新相对布局）；关闭生成；Wilson CI；消融与 N1–N5 | M6 | [ ] 报告成功率+CI、失败类型、协调指标；[ ] 单臂/独立双臂/顺序双臂对照齐全；[ ] 跨进程重启可复现 |

**保留/合并/删除**：保留单臂 `Pick/Place` 作为子技能与回归、单臂推 Oracle 作为单臂参考；原 M4 单臂推并入 M5 Oracle 的单臂分支；`pull_object` 从“第二生成任务”降为 DSL fixture/负样例；圆盘推从 headline 降为单臂回归；单臂控制 bring-up 仅内部调试，不作验收。

## 五、双臂任务与评测

**T1（首版）双把手锅/托盘共持搬运**。锅 4–5 kg（超过单臂 3 kg 额定负载；按 μ=0.8，每臂法向约 25–31 N，内力带 30–45 N、上限 40–50 N，低于 Franka Hand 连续 70 N）。不要用 6–8 kg：防滑下限已 37–49 N，μ=0.4 时 74–98 N，超过连续夹持力。把手间距 250–300 mm（>80 mm 开口），目标高 120–150 mm，锅内放球或要求液面不洒，全程倾角 <5°；Hard 加 650 mm 窄通道。

**T2（扩展）一臂扶持、一臂插入**。带槽容器圆底或悬空 150 mm，另一臂以 2–5 mm 间隙插入销/电池（robosuite TwoArmPegInHole、ALOHA slot battery 风格），需要 `MaintainConstraint`。

**必须双臂的论证（N1–N5）**：N1 单臂不可行（几何+倾角+负载，单臂基线预期 0/100）；N2 不可分解（`CoHeld` 要求同时抓持，先左后右一旦释放就不成立）；N3 协调必要（独立双臂基线相对位姿、内力、滑移显著变差）；N4 并发（成功要求同时接触、同时抬升、同时保持水平）；N5 效率（单臂成功率显著低或 makespan 显著长）。Handover 不作 headline：单臂可在交接位放下再抓，除非场景禁止放置。

**成功判据**：`InRegion ∧ Stable(1s) ∧ Upright(<5°) ∧ BothArmsAtRelease ∧ 搬运中 CoHeld ∧ ¬SafetyStop ∧ ¬ProhibitedContact ∧ max_force≤F_max ∧ 滑移≤2 mm`。

**指标**：成功率、相对位姿误差、内力、负载分配 `|α−α*|`、滑移、臂-臂最小距离、同步误差、规划/验证耗时、LLM token、makespan。

**样本量**：主结果每条件 100 rollouts；L3 每类 50–100 场景（真实 90%、Wilson 下限 ≥80% 约需 54；20 个不够：18/20 的 95% CI 是 [69.9%, 97.2%]）；独立生成 30–50 次（9/10 的 CI 是 [59.6%, 98.2%]）；配对 McNemar（80%→90%、20% discordance 约 157 对）；5–6 个消融用 Holm–Bonferroni；L3 可用序贯停止。

**基线/消融**：单臂 mask、独立双臂（无协调约束）、顺序双臂 vs 联合、无内力调节、无 `MaintainConstraint`、无 L3、Oracle。预期：单臂 T1 0/100；独立双臂成功率下降、内力/滑移上升；顺序双臂在 T1/T2 失败或 makespan 显著差。

## 六、双臂控制与安全

**首版必须做**：
- 500 Hz 协调层：相对雅可比任务 + 内力前馈 + 关节限位/自碰撞 QP；每臂力矩阻抗 500 Hz–1 kHz。控制频率与 timestep 配对（500 Hz↔2 ms）；1 kHz 只作目标，Python 下用 DAQP/quadprog，不用 OSQP 紧容差；控制循环放主循环，不用 `mjcb_control`。
- 相对位姿与内力：`J_rel` 由两臂末端雅可比经伴随变换组合；内力位于抓取矩阵零空间；`load_share` 归一。
- 协调停机状态机与 `stop_scope/stop_category`；共持不切单臂；`safety_stop` 禁止 `Release`。
- 臂-臂距离：`mj_geomDistance` 固定 link-pair，`distmax=0.10`；仿真 50/100/20 mm；真机按 42–48 ms 反应、0.1 m/s 估算约 111 mm。
- 快照：`mjSTATE_INTEGRATION` + 控制器状态 + `T_base_left_right` + RNG；定义 `state_hash`。

**可后置**：完整动态 HQP、wrench 观测器、真并行/时序规划、真机、视觉、VLA/RL。
**声明边界**：MuJoCo 监控器是研究原型，不等同 ISO 10218-1/-2 或 ISO/TS 15066 符合性；真机需按 ISO 12100 风险评估、ISO 10218-2 集成、按 PLr 选安全控制器。

## 七、文献定位

| 方向 | 代表工作 | 关键点 | 与本项目关系 |
| --- | --- | --- | --- |
| 双臂 TAMP/调度 | ScheduleStream: Temporal Planning with Samplers for GPU-Accelerated Multi-Arm Task and Motion Planning & Scheduling（Garrett & Ramos, 2025, arXiv:2511.04758） | 传统 TAMP 常“only one arm is moving at a time”，双臂需调度层 | §3.4 必须决定 macro-action 或 temporal |
| 双臂协作规划 | DAG-Plan: Generating Directed Acyclic Dependency Graphs for Dual-Arm Cooperative Planning（Gao et al., 2024, arXiv:2406.09953） | 用依赖图组织双臂协作 | 对比“协调是否被显式建模” |
| 规划器 | PDDLStream（Garrett, Lozano-Pérez, Kaelbling, ICAPS 2020, arXiv:1802.08705） | 计划是动作实例有限序列 | 说明为何不能直接表达同步 |
| 双臂控制 | Caccavale et al., IEEE/ASME T-Mech 2008；Erhart & Hirche, IEEE T-RO 2015 | 相对位姿阻抗；内力分析与负载分配 | §3.5 协调层的直接依据 |
| 双臂基准 | RoboTwin（Mu et al., ECCV 2024）；RoboTwin 2.0（2025）；PerAct2（Grotz et al., 2024, arXiv:2407.00278）；BiGym（Chernyadev et al., CoRL 2024）；robosuite TwoArm（Zhu et al., 2020） | 14-DOF/双臂任务与成功判据 | 只借任务语义与协议，不直接比数字 |
| LLM 双臂 | LLM+MAP（Chu et al., 2025, arXiv:2503.17309）；SViP（Chen et al., 2025, arXiv:2506.18825）；LABOR、ViLaIn-TAMP、BiPOP、SDAR、cuArms、APEX-MR（A4 调研列表） | LLM 做双臂编排/技能选择 | 写入 §7 前逐篇补全 venue/URL |

与 §7 novelty 的关系：现有差异化句“LLM 合成接触类技能 + 编译 + 验证 + 复用”用一条臂就能成立，双臂本身只会被审稿人看成工程量。只有把“协调”作为被合成的对象，贡献才成立。建议改写为：LLM 从模板选择协调模式（parallel/sequential/phase-locked）、分配手臂与角色、生成 `T_rel`、内力带、负载分配与接触转移参数，编译为带 arm 索引的 PDDL 动作与成对采样流，经协调感知的 L2/L3 验证后入库，并按 `coordination_scope` 在新布局复用。对比表加五行：臂/角色分配、相对位姿与内力、接触转移/handover、协调感知验证、协调范围复用。A4 的判断是截至 2026-11 没有工作同时做到这五点；论文中需逐篇核对后写成“最接近的 SViP 需手写 PDDL、ViLaIn-TAMP 技能固定、LABOR/LLM+MAP 无物理验证”。

## 八、风险与取舍

| 风险 | 表现 | 应对 |
| --- | --- | --- |
| 工期 1.5–2× | 平台/控制 1.5–2×，规划/验证 2–3× | M2 后设 go/no-go；先做 T1，T2 可砍 |
| 14-DOF 规划爆炸 | 联合采样超时 | leader-follower 降维、macro-action、成对 stream、预算、pilot 测时间 |
| 双臂资产 | FR3 Duo 无手无桌；forcerange 陷阱 | M1 前平台 spike；逐项断言执行器上限 |
| 顺序 TAMP 闲置臂 | 一条臂干活、另一条不动 | 任务必须要求并发；顺序基线不差就改任务或上 temporal |
| 验证成本 | L3 每类 50–100 场景 | 分层验证、并行、序贯停止、L0–L2 先过滤 |
| 真机成本 | 2×FR3 约 $65k–$75k；Panda 停产；ALOHA $18k–$20k 但 6-DOF/50 Hz | 首版仿真 only；真机单列预算 |
| 双臂方差 | 20 次试验 CI 过宽 | 100 rollouts/条件；先 30–50 pilot 估方差 |
| 基准不可比 | 自定义任务被质疑 | 映射 TwoArmLift/TwoArmPegInHole，声明不与 RoboTwin/BiGym 比数字 |

如果只能做一半：先砍 `pull_object`、圆盘 headline、T2、handover、真机、完整 HQP；**不能砍** arm 索引谓词、双臂验收、协调停机与臂-臂距离、DSL 协调字段、单臂反事实基线。这些是“是不是双臂系统”的定义性内容，后补等于返工。

## 九、双臂版 TASKS.md 修改清单

| 章节 | 要改的内容 |
| --- | --- |
| 开头修订说明 | 加范围决策（B-lite）、成本与取舍；删除“双臂阶段再引入” |
| §1.1 | 表格加两行：人工提供协调原语/成对采样器/闭链 IK/内力；LLM 生成协调模式、角色、`T_rel`、内力、负载、同步；明确禁止闭链控制器与 14 维轨迹 |
| §3.1 | failure 类型与字段（第三节第 9 条） |
| §3.2 | 谓词表、判定方法、不变式（第 3 条） |
| §3.3 | DSL 字段、`cohold` 示例、`validation.coordination`、编译器检查（第 7 条） |
| §3.4 | 计划语义决策、14-DOF、碰撞、搜索控制、域版本（第 4 条） |
| §3.5 | 移入 `ApplyWrench/MaintainConstraint`，加 `Cohold/BimanualMove/ReleaseOne/Handover/Wait`，三层控制与频率配对 |
| §3.6 | 协调停机、`stop_scope/category`、`d_min`、内力/滑移/新鲜度、非认证声明 |
| §4 | L0–L3 双臂化、成功合取（第 8 条） |
| §5 | 目录加双臂规划与协调控制模块 |
| §6 | 机器人模型、14 个力矩执行器、碰撞对、快照 flag、实时性 |
| §7 | 差异化句、对比表五行、相关工作（第七节） |
| §8 | 技术主线加 Bimanual Coordination |
| §9 引言 / 9.1 | 双臂主场景 9.1b；圆盘降为单臂回归 |
| §9.2 | M1–M7 重排（第四节） |
| §9.3 | 指标与消融（第五节） |
| §9.4 | 复杂度取舍、砍项、首版仿真 only |
| §9.5 | 新增双臂风险行 |

一句话：双臂版的关键不是“多一台 Panda”，而是把 arm、协调、内力、停机、验证和统计写进首版验收合同；否则 M1–M7 全过，交付的仍是两台单臂。