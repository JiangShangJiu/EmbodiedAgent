# TASKS.md 审阅报告：不足、漏洞与修订建议

审阅对象：`/home/xiaomeng/code/EmbodiedAgent/TASKS.md`（488 行）。方法：逐节核对原文，对照 PDDLStream/Fast Downward/MuJoCo 源码与本机复现，检索 2023–2026 工作，并对 24 条发现做对抗核验。核验后多条原 critical 被下调，M02 的“M4 不可实现”被推翻；M21–M24 无独立验证票，标为低置信。只写核验后仍成立的问题。

## 一、P0/P1 必须修清单（12 条）

### P0：阻断里程碑

1. **§3.3/§3.5 DSL 按字面不可解析。** `add: [AtPose(o, p2)]` 在 PyYAML 6.0.1 与 ruamel 0.17.21 下都解析成 `['AtPose(o','p2)']`，§3.1 failure 块直接 `ScannerError`；`pre_contact/retreat/toward_object/cartesian_path` 无定义，5 个执行步骤缺 frame。M3 的“一份描述编译四种产物”无法实现。

2. **§3.5 力矩执行器会被 Menagerie `ctrlrange` 静默钳位。** 直接换 `<motor class='panda'>` 后 ctrl=50 只得 2.8973 Nm（joint2 1.7628，joint4 正向 -0.0698，joint6 负向 -0.0175）。M2 阻抗跟踪与 M4 接触力整体失真。

3. **§6/M1 快照验收可在快照完全损坏时通过。** `mjSTATE_PHYSICS=14` 不含 warmstart/ctrl；`mj_setState` 后不 `mj_forward` 时 xpos 差 0.3036 m；`mj_resetData` 的 qpos0 有 ncon=10 自碰撞。M6 离线回放与 L2/L3 隔离不可信。

4. **M5 的 L3 门槛统计功效不足且修正协议未定义。** 16/20 的 Wilson 95% CI 为 [0.584,0.919]；真实 70% 技能单轮通过率 23.8%，5 轮独立近似约 74%。原文未规定是否重采样、候选是否必须不同、同一候选能否重复 `validate_skill()`。

5. **M4/M6 留出集直到 M6 才首次固定，无预注册、封印、访问日志和技能版本规则。** 10 次 M5 运行中加载哪个技能版本未指定，存在 best-of-10 选择空间。

6. **§9.1/M2 的 `symbolic_unreachable` 与 `unsatisfied: [Graspable(disk)]` 没有产生算法，`Graspable` 判据有歧义。** `Graspable` 是静态事实，乐观 PDDL 可由 Fast Downward 证明不可解；但 stock `pddlstream.solve()` 无解时只返回无计划，不暴露 INFEASIBLE 或未满足前提。圆盘上下表面间距 40 mm ≤ 70 mm，按字面可判真。

### P1：投稿/交付前必须修

7. **§4 的 L0–L3 验证程序，注册的却是算子+stream。** 没有一级检查前置条件必要性/充分性、add/del 与观测 delta 一致、frame 条件；`effect: {check: AtPose(o,p2), tol: [0.01, 5deg]}` 的 10 mm 比 §3.2 的 AtPose 5 mm 宽一倍；M3 的“相同计划”没有等价判据。

8. **§3.2/§3.3 谓词、stream、采样器接口未形式化。** `PullFeasible` 被使用却不在判定表；谓词无 fluent/static/derived/certified 分类，certified 不得进 effects/负前提的规则未写；stream 缺 `:dom` 与 `Pose/Traj` 类型事实，中间位姿无 producer；采样器只有未定义的 `far_side`。

9. **§3.3/§3.6 接触力限值与物体物理不符，`safety_stop` 后无恢复路径。** 圆盘 μ=0.4 滑动力 1.18 N，`force_threshold: 3.0` 触发时物体已被推动；`max_force: 25.0` 远超需要；M2 最小监控无接触力；M4 的超力注入没有执行通道。

10. **§9.3 成功率、失败类型、开销指标缺定义。** 未规定评估时点、`safety_stop` 的 run 是否算成功、失败类型是否互斥及分母、耗时/token 只报均值没有中位数/IQR。

11. **§9.3 消融缺少隔离 LLM、TAMP、持久化、检索的基线，20 场景无功效分析。** 没有随机/网格 DSL 搜索、无持久化重生成、检索式库、LLM 生成 DSL 但不经 TAMP；McNemar 要 b≥6 才 p<0.05。

12. **§7 新颖性 claim 过宽，相关工作表低估近邻（未验证，低置信）。** 六件事捆在一起，算子生成、代码技能库、LLM+TAMP 已有多条 2023–2026 工作覆盖；可辩护的窄点是“同一 DSL 同时编译声明式 stream + 认证事实 + 执行程序 + 验证规则，面向接触类非抓持技能”。

## 二、按章节的详细问题

### 2.1 §3.1–§3.5 符号模型与 DSL

**① `symbolic_unreachable`/`Graspable`【部分成立｜原 critical→major】**
原文：`unsatisfied: [Graspable(disk)]`；`Graspable(o) | 存在一对平行对向面，间距 ≤ 夹爪最大开口 − 10 mm……`；M2“圆盘任务应得到 symbolic_unreachable 证据”。
问题/证据：PDDLStream 只对可行问题半完备 [1]；`Graspable` 静态事实使乐观 PDDL 不可解，FD exit 11 可证明，但 stock `solve()` 默认 `max_time=INF`，无解只返回 `(None, INF)`，不输出 `unsatisfied`。§9.1 的诊断链只是文字。`Graspable` 未限定法向/接近方向，圆盘可按上下表面判真。
后果/修法：M2 能否通过取决于实现者是否补了乐观 FD 包装与反向可达性。增加独立诊断器（静态闭包+反向可达性+proof_chain），解析 FD 11/12/23；`Graspable` 改为“法向近似水平、可从上方接近的竖直对向面，抓取高度处沿闭合方向宽度 ≤ 实际开口−余量”，M1 写方块=true、圆盘=false 的期望值并加负例。

**② L0–L3 验证对象不一致【部分成立｜major-high】**
原文：`L2 单快照试运行`、`L3……成功率达到阈值`；`tol: [0.01, 5deg]` vs `AtPose……5 mm / 5°`；M3“相同种子下得到与 M2 相同的计划”。
问题/证据：四级无前置条件必要性/充分性、add/del 与观测 delta、frame 检查；效果容差由技能自声明且 10 mm 宽于谓词阈值；§1.1“任务验收容差”未定义。PDDLStream 默认 adaptive、`max_time=INF`、FD `max_planner_time=30`，计划受墙钟预算影响 [1][2]。
后果/修法：错误动作模型可注册。新增 L2.5（全前提正测试、逐前提置假 near-miss、效果 precision/recall、frame），强制 `effect_tol ≤ 5 mm/5°`，定义计划等价为规范化 grounded 动作序列相同且连续参数在容差内。

**③ `AtPose`/`InRegion`/`HandEmpty` 语义【部分成立｜medium】**
原文：`add: [AtPose(o,p2)] / del: [AtPose(o,p1)]`；`InRegion` 派生式与“投影轮廓+速度<1 mm/s 持续1 s”两套定义；`HandEmpty() | 夹爪与任何可移动物体均无接触`。
问题/证据：PDDL 无唯一性约束，残留 `AtPose(o,p_old)` 可推出假 `InRegion`；但需第二份 AtPose 且 Contained 被认证，属“可能”而非必然；§3.2 第120行执行后重判、§9.1 ±30 mm 裕量和 M1 压线测试部分缓解。`HandEmpty` 用“无接触”与 PDDLStream 的“未抓持”冲突；pull_object 末尾撤离+Observe 使动作边界自洽，真正缺口是接触中失败/停机重规划、Grasp 抬升 2 cm 的 AtPose 记账。
后果/修法：L0 增加删除完备性检查与实测位姿回注规则；区分 `Empty`（未抓持）与 `InContact/NoContact`；Grasp 明确 2 cm lift 是否回落。PDDL 2.1 无对象值函数，“函数式 AtPose”不可直接落地。

**④ 谓词/stream/采样器接口【部分成立｜M11、M07 medium；M15 high】**
原文：`每个谓词都必须有可执行的判定方法`；`PullFeasible……由 stream 认证`；`inputs: [o,p1,p2] / outputs: [c,traj]`；`params: {approach: far_side, contact_height_ratio: 0.5, max_segment: 0.10}`。
问题/证据：`PullFeasible` 不在判定表；无 kind 分类，`del: [Graspable]` 或负前提查不出；但“L0 unsound”说过头，stream 是可执行认证，L1–L3 可兜底。stream 缺 `:dom` 和 `Pose/Traj` 类型事实；p2 最终目标可由域层 `sample-region-pose` 绑定，但中间位姿无 producer；`max_segment: 0.10` 是 pull_object 参数，“段”未定义，故“150–350 mm 矛盾”不成立；Zhou et al. [18] 未声称单点推不能开环稳定，Heins & Schoellig [19] 的 2 m 上界不能推出 350 mm 阈值。采样器无参数目录，`far_side` 无枚举/坐标系/单位。
后果/修法：增加谓词声明表（name/arity/types/kind/polarity/effectable），certified 只正前提、恰好绑定一个 stream、不进 effects；stream 加 `:dom` 与 `Pose/Traj` 事实，规定每个 pose 参数 producer，L0 做目标连通性检查；首版不做多段则明确禁止；建立采样器 YAML/JSON Schema 目录，L0 校验 enum/range/unit。

**⑤ DSL 安全加载与注册表【部分成立｜high】**
原文：`YAML + 自定义 DSL | 用 JSON Schema 校验`；`register_skill()……登记通过验证的技能`；M3“区分候选、已验证和已注册状态”。
问题/证据：示例不可解析；缺 frame/timeout/旋转刚度；注册表无状态转移、原子写、并发、注销/回滚；未规定只有 validated 才能注册、验证绑定候选 hash、Agent 能否跳过 validate；技能名无正则，存在路径穿越和 PDDL/prompt 注入。文档已在 §3.1/§3.6/§4.5/M5 写明“仅验证通过才可注册”，缺的是代码强制。
后果/修法：半可信候选可用重复键覆盖 `max_force`、NaN 绕过比较、技能名穿越 registry。改为 typed AST/JSON wire format；每原语 JSON Schema；安全加载器（拒绝重复键/alias/NaN/路径穿越）；注册表状态机+原子写+候选 hash；`register_skill()` 代码层拒绝非 validated；`global_limits.yaml`。

**⑥ Oracle 泄漏面【部分成立｜medium】**
原文：M4“Oracle 技能（两指包络推）……Agent 运行时和提示词都不可访问”；M5“自动检查提示词和初始库中不含 Oracle 技能内容”；§3.3 `pull_object` 是完整技能定义；§9.1 NOTE 又写“Oracle 采用两指张开包络推”。
问题/证据：`pull_object` 的 `MoveToPose→EstablishContact→CompliantMove→MoveRelative→Observe` 正是接触技能完整配方；NOTE 直接写出推法；M5 只查提示词和初始库。但 Agent 按 §3.1/M2 只有任务级工具，无 file/shell；§9.5 要求记录全部提示词，故不是“已泄漏”，是可见性边界、few-shot 来源、registry 扫描范围未定义。
后果/修法：Oracle 隔离升级为进程/FS 级，排除 `benchmarks/`、`TASKS.md`、`docs/`；few-shot 改为无关的 Pick/Place 骨架；`pull_object` 移到人类-only 文档；泄漏检查覆盖全部请求 payload。

### 2.2 §3.5–§3.6 控制与安全

**⑦ 力矩执行器【部分成立｜high】**
原文：`首版将手臂改为力矩执行器……用 qfrc_bias 补偿重力和科氏力，仿真步长 1–2 ms`。
证据：Menagerie 7 个手臂 actuator 是 `ctrlrange` 为关节位置范围的 affine 位置伺服；直接换 motor 后 ctrl=50 被钳到 2.8973 Nm，joint2 1.7628，joint4 正向 -0.0698，joint6 负向 -0.0175。`qfrc_bias` 不含 `qfrc_passive`（dof_damping=1）；`mj_step` 后读 bias 是上一状态，宜 `mj_step1→控制器→mj_step2`。500 Hz–1 kHz 与 1–2 ms 可自然配对（500 Hz↔2 ms、1 kHz↔1 ms），但文档未写 control_hz/decimation。
后果/修法：M2 写逐字段改造（gainprm=1、biasprm=0、biastype=none、ctrllimited/ctrlrange 改力矩范围、forcerange joint1–4 ±87/joint5–7 ±12），加 50 Nm 力闭环单测；控制律加 `-qfrc_passive`；明确控制周期。

**⑧ 夹爪力尺度【部分成立｜medium】**
原文：`Grasp | 闭合至宽度或力阈值，再按 Holding 判据确认`；`夹爪可保留带力限的位置控制`。
证据：actuator8 的 ctrl=255 是张开命令；50 mm 开口闭合时约 2.5 N tendon / 1.25 N 每指（全开 80 mm 才 4 N/2 N）。μ=0.8 时两指总摩擦约 2.0 N，对 0.981 N 重力约 104% 裕量；μ=0.56 时约 1.4 N，仍大于 0.981 N，所以“±30% 摩擦必滑”不成立。真实 Franka Hand 连续 30–70 N，仿真仍弱一个量级。
后果/修法：文档记录仿真力尺度并真机重标定；用 50 mm/μ=0.56 抓取测试；推接触不要假设刚性指，给出指柔度或改用闭合夹爪平面推。

**⑨ 摩擦/接触参数【部分成立｜medium】**
原文：`场景中显式设置 friction、condim、solref / solimp，并在分布式验证中随机化摩擦系数`。
证据：MuJoCo 同优先级 geom 的接触参数按 friction/condim 逐元素最大、solref/solimp 按 solmix 加权平均；只设圆盘 0.4 会被桌面默认 1.0 掩盖（实测接触 friction=1.0、solref=0.011）。condim=3 使圆盘自转阻力不足”不成立：圆柱–平面 3 个轮缘接触点的切向摩擦已使 0.2 rad/s 自转在约 50 ms 内停止，condim=4/6 影响可忽略。
后果/修法：0.4/0.8 写到接触双方或 `<pair>`；condim 至少 4；随机化完整摩擦向量需 `<pair>`（geom 级只有一个切向系数）；M1 增加接触参数读回验收。

**⑩ 安全限值与恢复【部分成立｜原 high→major】**
原文：`force_threshold: 3.0`、`max_force: 20.0/25.0`；§3.6“接触力上限……任一越界立即停机”；M2 最小监控只有“关节限位、速度、禁止接触对、工作空间”。
证据：圆盘 W=2.943 N，μ=0.4 滑动力 1.177 N；3 N 是滑动力的 2.5 倍，触发时物体已被推动。20/25 N 不会“推倒”自由圆盘（μ=0.4 先滑动；20 mm 处倾覆阈值 8.09 N 但需 μ≥2.75 才能形成支点），但会造成滑动/冲击，被 20 mm 挡边挡住时可爬升。M2 监控无接触力，M4 超力注入无执行通道；§4 未覆盖 `safety_stop`，9.3 无 recovered/aborted/恢复耗时。ISO/TS 15066、ISO 10218 等对首版纯仿真属范围外；文档也未写 cutoff/20–5 Hz，相关指控不成立。
后果/修法：按物体给限值表（圆盘推 3–5 N、方块 ≤1 N），EstablishContact 阈值 0.3–0.5 N 或位移/速度守护；§3.6 给数值化全局上限；M2 加接触力/自碰撞/finger–table 或明确移到 M4；定义停机动作（冻结→力降后柔顺回撤→零力矩）与 RUN/PROTECTIVE_STOP/FAULT 状态机；9.3 加 recovered/aborted 与恢复耗时。

### 2.3 §4 与 M5 生成验证

**⑪ L3 协议与统计【部分成立｜critical→major】**
原文：`L3 在验证分布上抽取 20 个场景，成功率 ≥ 80% 且无安全越界才可注册。每级失败返回具体步骤和实测值，让 Agent 修正候选。分别限制……候选修正次数（建议 ≤ 5）和总验证时间。`
证据：16/20 Wilson 95% CI [0.584,0.919]；真实 70% 技能单轮 23.8%，5 轮独立近似约 74%；真实 80% 单轮被拒 37%。修正语义（改 DSL 还是重生成、候选是否必须不同、20 场景是否重采样、同一候选能否重复 validate）未定义；负例只有 2 个，不能估计假接受率。文档已有候选修正上限与总验证时间、M6 独立留出+Wilson CI、运行时安全监控等缓解，故不是“无预算”。
后果/修法：拆 feedback split（约 10 场景，可见可重复）与 confirmation split（≥100，Agent 不可见，每候选只跑一次，用 SPRT 早停）；预注册修正/候选上限并做 Holm；负例覆盖 L0/L1/L2/L3；给 episode/墙钟/USD 预算。30–50 场景对 Wilson 下限 0.8 过严，只能报 CI，不能声称 ≥80% 下限。

**⑫ 样本量与 run 定义【部分成立｜critical→major】**
原文：M2“20 组……≥90%”；M4“20 个场景……≥90%”；M5“≥10 次（不同种子）”；M6“≥20 组……建议成功率 ≥80%（同时报告 Wilson 95% 置信区间）”。
证据：18/20 Wilson [0.699,0.972]；20/20 [0.839,1.000]；10/10 [0.722,1.000]；真实 90% 系统约 32% 概率通不过 ≥18/20；M5 的 10 次只要求报告比例，不是 80% 门槛；M6 已要求 Wilson CI 且“建议”而非硬判据。真正缺的是 run 定义：新进程、新库（仅 Pick/Place）、新 LLM 上下文、种子作用域。
后果/修法：20 场景只标 smoke/regression，不声称 90%；若用 Wilson 下限证明 ≥90%，至少 35/35；估计 90%±5% 需 n≈139；M5 报告 30–50 次独立 run 的 Wilson CI；定义 run=新进程+新库+新 LLM 上下文+`SeedSequence.spawn` 子流，并同时报 run-level 与 scene-level cluster bootstrap。

**⑬ 留出集与技能版本【部分成立｜critical→major】**
原文：M4“与留出场景隔离”；M6 首条才“固定……留出测试的场景配置，留出场景不参与生成或调参”；9.3“同一组种子和留出场景”。
证据：全文无 holdout 创建时间、SHA256/封印、访问日志、预注册；M6 未说加载 10 次 M5 运行中的哪个技能版本。若 10 个技能真实都是 80%，在 20 场景挑最好的一个，期望约 18.5/20（92.6%），P(最高≥18/20)≈90.1%（独立近似）。但 9.3 的 6 个预声明配置在固定留出集上各跑一次是常见配对评测，不能据此断言“已污染”。
后果/修法：M4 结束前一次性生成 validation/ablation/M6 holdout，写 scene ID/seed/参数/SHA256；M6 holdout 封存到 M6 只跑一次；M5 前预注册技能版本选择规则（固定某次 run，或评测每个 run 产物并报分布，不挑最好）；消融用独立 ablation set；写 1–2 页 analysis plan 并 hash。

**⑭ 复现与版本【部分成立｜high】**
原文：`MuJoCo 3.x`；`状态快照用 mj_getState / mj_setState`；M1“相同配置和种子重置两次”；M5“主任务场景的状态哈希与验证前一致”。
证据：未 pin MuJoCo/PDDLStream/FD/Menagerie 版本/commit/Docker digest；未指定 `mjtState` 掩码；M1 不测快照往返；本机 3.4.0 下 PHYSICS=14 不含 warmstart，setState 后不 forward xpos 差 0.3036 m，resetData qpos0 有 ncon=10 自碰撞；3.5.0 起 `mjSTATE_HISTORY` 插入 1<<4，状态布局漂移。M6 回放已保存候选不依赖 LLM 复现，但生成过程复现仍需 exact snapshot ID/system_fingerprint；L3 只随机化摩擦/质量/位姿，不随机化 solref/执行器增益。
后果/修法：pin 版本/commit、`image@sha256`、lockfile；快照用 `mjSTATE_INTEGRATION`，记录 version+mask+size+sha256，恢复后 `mj_forward`；M1 验收改为“接触中快照→步进 K=200→恢复→重放 K 步→哈希逐位相等”，用 PHYSICS 做负对照；重置用 `mj_resetDataKeyframe(home)` 并断言 ncon=0；M5 哈希包含 model 数组+XML hash+版本；JSONL 日志 schema；seed 树。

**⑮ 复用范围与检索【部分成立｜high→medium】**
原文：§9.1 第4步“改变圆盘起点和蓝区位置……加载同一技能版本，按新几何条件重采样接触点和轨迹”；M6“一半叠加摩擦和初始位姿扰动”；`CompliantMove: {stiffness: [800,800,400], max_force: 20.0, max_speed: 0.05}`。
证据：M6 不扰质量，L3 却把质量±20%/摩擦±30%记为“适用范围”；skill schema 无 scope 字段，规划器/执行器不读取；检索无查询表示、索引、排序、同名多版本选择。§7 已把首版复用限定为“跨进程、跨布局”，不是跨物体/跨任务。
后果/修法：二选一——把 claim 缩到几何复用，删除质量/摩擦暗示；或增加 in-scope/shifted 两组，shifted 用参数自适应或显式拒绝。skill schema 加 scope 并编译成 guard；定义检索签名/排序/版本遮蔽，返回带版本和 scope 的 top-k；增加 M6b：库中 ≥5 个技能（含干扰/旧版本），测检索 precision/recall、计划成功率、耗时和 token。

### 2.4 §9.2–§9.3 实验设计

**⑯ 指标定义【部分成立｜high→medium】**
原文：`生成成功率（独立运行中技能注册并完成原任务的比例）`；`各失败类型占比`；`各验证级拒绝分布`；`平均修正轮数`。
证据：未规定评估时点（动作结束/1 s 后）、`safety_stop` 的 run 是否算成功、失败类型互斥/优先级、分母是 run/scene/episode、耗时/token 的中位数/IQR。InRegion 已含“<1 mm/s 持续 1 s”，所以“瞬时进入”质疑不成立；M4/M5/M6 均写“无安全越界”，只有 M2 缺；§4/M5 已有采样/修正/验证预算，缺 USD。
后果/修法：预注册主终点：最后一个原语后固定 T=2 s 评估，成功=InRegion 为真且整个 episode 无 `safety_stop`/不可恢复碰撞；失败按互斥层次只记一个主因（safety_stop > execution_failure > planner_failure）；每个率写清分母；时间/token 报 mean/median/IQR/p95；加 USD 与每成功成本。

**⑰ 基线与功效【部分成立｜high→medium】**
原文：9.3 消融表只有完整系统、去结构化诊断、去 L3、去执行器重规划、Code-as-Policies、Oracle 六行；`同一组种子和留出场景`。
证据：缺随机/网格 DSL 搜索、无持久化重生成、检索式库、LLM 生成 DSL 但不经 TAMP；Code-as-Policies 同时改掉 DSL 和 TAMP，不能隔离 TAMP；Oracle 与 M2/M6 的 Pick/Place 基线已存在，去 L3 消融也已存在，所以“完全没有对照”不成立。20 场景 McNemar b=4 p=0.125、b=5 p=0.0625、b=6 p=0.031，只能检测大效应；文档未做功效分析。
后果/修法：加 2×2 factorial：{LLM-generated, Oracle/random/retrieval} × {TAMP, direct execution}，再加 persistence on/off、validation on/off；所有对照共用同一 8 原语、Safety Monitor、L0–L3、LLM snapshot、token/墙钟预算；预注册一个主对比，其余 Holm；用 ≥96 对（按不一致率）或 ~199/组，或明确标 exploratory 并报效应量+CI。

**⑱ Oracle 几何与硬件【部分成立｜核心“不可实现”被推翻】**
原文：§9.1“圆盘直径 110 mm……直径大于 Panda 最大开口 80 mm”；NOTE“Oracle 技能采用两指张开包络推”；M4“Oracle 推技能（两指包络推）”。
证据：若“包络”指两指跨在圆盘两侧，80 mm 净开口确实跨不过 110 mm；但平行夹爪推圆柱的正确几何是两指在圆盘近侧对称接触，开口 O<D 时接触法线有前进分量：O=80、D=110 时约 0.686，因此“不可夹”与“可推”可同时成立。手册 p.10 Travel Range 80 mm、p.12 指间距 25–105 mm 是两指外侧跨距，净开口约 80 mm（手册未在本轮独立复核）。真正缺陷是文档未定义 Oracle 的开口、接触高度、两点间距；§3.2 的 `Graspable` 按“平行对向面”判圆柱过于方块中心化。
后果/修法：写明包络推的接触几何（近侧两点、开口、接触高度），锁定标准指尖/安装；`Graspable` 改为按抓取高度处沿闭合方向的宽度判定，加 50/90/110 mm 圆柱测试。不要把“M4 不可实现”写进论文。

**⑲ 感知范围【未验证｜低置信】**
原文：§1 把“环境感知”列为六项能力之一；§9.4 说“视觉感知……列为后续里程碑”；§2“Environment 提供机器人和场景观测”。
问题/证据：全文无观测模型、状态估计器、噪声/延迟/遮挡设计，也没有一句“首版全状态可观测（ground truth）”；M1 的观测验收只测重置一致性；`Holding`（抬 2 cm、偏差<5 mm）和 `InRegion`（<1 mm/s 持续 1 s）对状态误差敏感。
后果/修法：在 §1.1/§2 明确“首版全状态可观测，所有指标是感知理想化上界”；验证分布拆成 scene_pose_noise 与 estimation_error；给最小观测模型/estimator stub；M6 增加 GT 与 estimated-state 对照并报告性能下降。

### 2.5 第7节文献定位

**⑳ 新颖性 claim 过宽【未验证｜低置信】**
原文：`差异化定位不在单项能力，而在以下组合：无示教条件下由 LLM 合成接触类技能，同时编译出符号算子和连续采样流，经分布式物理验证后入库，并在新布局中被 TAMP 规划器复用。`
问题/证据：六件事捆在一起，逐项都有近邻：LLM 生成算子/谓词（LG-SAIL、LODGE、PDDL-ART，待核实）、代码智能体合成 TAMP 组件（Merler et al.，待核实）、LLM PDDL+验证+技能库（Neuro-symbolic Hierarchical，待核实）、VLM+TAMP 非抓持（AdaptPNP，待核实）、LLM+接触（CoRAL，待核实）、非抓持推+TAMP（Synergistic TAMP+RL，2023）、代码技能库（Voyager、ASPIRE、SkillComposer、CaP-Agent0，后三者待核实）。§7 表还把 LLM Agent 的“动态规划域扩展”写成“—”，与上述工作不符。
后果/修法：把 claim 缩到“同一 DSL 同时编译声明式 PDDLStream stream + 认证事实 + 执行程序 + 验证规则；对象是接触类非抓持技能；技能带版本与验证分布；无示教=不提供目标技能示教”。加“最近工作与差异”逐篇说明；把上述工作列入必引/待核实清单；改表：“动态技能生成”改为“部分（代码策略；已有持久技能库，无符号算子/stream）”，“动态规划域扩展”改为“部分（LODGE/LG-SAIL/PDDL-ART 可生成/扩展算子）”，“技能持久化与复用”改为“代码技能库已成熟；符号算子库少数”。

**㉑ “自主推理/自主验证”措辞【未验证｜低置信，但文献支持】**
原文：`自主推理由 LLM 承担`；§8“自主生成、验证、积累和复用”；§3.1“Agent 负责……推理决策……失败诊断”。
证据：LLM-Modulo [6]、PlanBench [7]、Stechly et al. [8] 表明 LLM 不能可靠独立规划或自验证，只能提出候选/解释失败，正确性需 sound external verifier。TASKS.md 实际架构已是 LLM-Modulo（LLM 调 `plan_task`，PDDLStream/FD 求解，L0–L3 验证，Safety Monitor 独立），文字没有承认。
后果/修法：全文改为“LLM 提出候选、解释失败；PDDLStream/Fast Downward 负责计划正确性；L0–L3 做统计验证；Safety Monitor 兜底”。`diagnose_failure` 的技能缺口判定写成确定性规则（symbolic_unreachable 且预算耗尽→缺口；execution_failure→先重规划），LLM 只解释和提候选；M5 记录诊断类型与真实原因，报告混淆矩阵；“持续进化”改为“技能积累与版本化复用”，明确没有模型学习/遗忘机制。

**㉒ “分布式验证/物理可行性”【未验证｜低置信，文本问题确定】**
原文：§4“L3 分布式验证：在验证场景分布上……运行”；§7 表“物理可行性验证 | 部分 | 可选 | 部分 | ✓（分布式仿真验证）”；§9.5“L3 并行运行”。
问题/证据：这是并行/批量场景采样，不是分布式系统（无多节点、通信、容错、一致性）；“物理可行性”在机器人语境通常指运动学/动力学/接触可行性，有限样本 MuJoCo 成功率不等于物理可行，更不等于安全。范围上，§9 开头和 §9.4 说 pull 是“第二个生成任务”，但 M5 只验收圆盘推、M6 只写“留出起点与目标区组合”，全文无 pull 的场景参数/成功判据/里程碑。
后果/修法：改为“场景分布上的并行批量仿真验证”“仿真统计验证”；§4 加一句“L2/L3 是有限样本统计筛选，不构成物理可行性证明或安全认证”。pull 二选一：写成正式里程碑（M5.5/M6b，给参数、接触方向、成功判据、样本量、依赖原语），或改为“后续扩展”并删除“第二个生成任务”。`pull_object` 标注“示意，未实现 PullFeasible stream”。

## 三、文献定位与必引工作

**需要改写的 claim**：
1. “无示教”必须定义为“不提供目标技能的示教轨迹/代码/参数”，并承认人工提供原语、采样器、谓词、验证流程；否则与 Code as Policies/Voyager 的“代码技能库”不在同一比较级 [9][10]。
2. “LLM 合成接触类技能”不能单独作为新颖点：CoRAL/AdaptPNP（待核实）已覆盖接触/非抓持，但生成的是策略/固定原语；本项目的差异应写成“生成的是带符号算子+stream+验证规则的技能”。
3. “编译符号算子和连续采样流”必须窄化为“同一 DSL 同时编译 PDDL Action、PDDLStream stream、执行程序、验证规则”，并引用 PDDLStream [1]；LG-SAIL/LODGE/PDDL-ART（待核实）已覆盖算子生成，不能声称首次。
4. “分布式物理验证”改为“场景分布上的并行批量仿真验证”；“物理可行性验证”改为“仿真统计验证”。
5. “技能持久化与复用”要承认 Voyager/ASPIRE/SkillComposer/CaP-Agent0（后三者待核实）的代码技能库；本项目的差异是“符号算子/stream 库 + 版本化 TAMP 复用”，不是“首次持久化”。

**必引工作（已核验）**

| 文献 | 作用 |
|---|---|
| Garrett et al., PDDLStream, IROS 2020, arXiv:1802.08705 [1] | 基础工具链；半完备性、stream/domain/certified 语义 |
| Helmert, Fast Downward, JAIR 2006；FD exit codes [2] | 符号不可解与 11/12/23 的区分 |
| Kambhampati et al., LLM-Modulo, ICML 2024, arXiv:2402.01817 [6] | “自主推理/自主验证”措辞 |
| Valmeekam et al., PlanBench, NeurIPS 2023, arXiv:2206.10498 [7] | LLM 规划能力边界 |
| Stechly et al., ICLR 2025, arXiv:2402.08115 [8] | LLM 自验证不可靠 |
| Liang et al., Code as Policies, ICRA 2023, arXiv:2209.07753 [9] | 代码策略基线；§7 必引 |
| Wang et al., Voyager, 2023, arXiv:2305.16291 [10] | 代码技能库/检索 |
| Lin et al., Text2Motion, ICRA 2023, arXiv:2301.11116 [11] | LLM+TAMP |
| Curtis et al., PRoC3S, CoRL 2024, arXiv:2401.12253 [12] | LLM+约束满足 |
| Silver et al., Learning Symbolic Operators for TAMP, IROS 2021, arXiv:2103.00589 [13] | 算子学习 |
| Guan et al., NeurIPS 2023, arXiv:2305.14909 [14] | LLM 构建 PDDL 域 |
| Wong et al., Ada, ICLR 2024, arXiv:2312.08566 [15] | 自适应规划表示 |
| Liu et al., LLM+P, 2023, arXiv:2304.11477 [16] | LLM+PDDL |
| Mendez-Mendez, IROS 2026, arXiv:2510.00182 [17] | LLM 集成 PDDLStream 的系统研究；支持“采样器人工提供” |
| Zhou, Hou, Mason, IJRR 2019, DOI 10.1177/0278364919872532 [18] | 推操作稳定性；不要误读为“不能开环” |
| Heins & Schoellig, RA-L 2024, arXiv:2401.17517 [19] | 开环推的失败距离上界；不能直接推 350 mm 阈值 |
| Dwork et al., Science 2015 [20]；Kapoor & Narayanan, Patterns 2023 [21] | 留出集复用与泄漏 |
| ManiSkill3 arXiv:2410.00425；RLBench arXiv:1909.12271；BEHAVIOR-1K arXiv:2206.08619；RoboCasa arXiv:2406.02523；LIBERO arXiv:2306.03310 [23]–[27] | 标准任务；至少接一个或声明不可比 |

**待核实（†不得直接引用，先查 DOI/arXiv）**：LG-SAIL（Cheng et al., TMLR 2026）、Merler et al. “Coding Agents for Generalized TAMP”（arXiv 2026）、LODGE（Kienle et al., 2025）、PDDL-ART（Kamale & Berenson, 2026）、AdaptPNP（Zhu et al., ICRA 2026）、CoRAL（Çiçek et al., RSS 2026）、Synergistic TAMP+RL（Liu et al., RA-L 2023）、SkillComposer（2026）、CaP-Agent0（2026）、NRTrans（IJCNN 2025）、ASPIRE（2026）、LLM-GROP（Zhang et al., IJRR 2025）。这些条目来自检索汇总，未完成二次核验；其中 Merler et al. 的“无手写 TAMP 组件”若属实，是与本项目最直接的竞争，必须在 §7 正面比较。

## 四、实验设计与统计修订

**样本量与区间**
- M2/M4 的 20 场景只作 smoke/regression：18/20 Wilson [0.699,0.972]，20/20 [0.839,1.000]，不能声称 ≥90%。
- 若要用 Wilson 下限证明 ≥90%：至少 35/35（下限 0.901）；若只估计 90% 附近，n≈139（±5%）。
- M5 生成成功率：10 次只作 case study（10/10 Wilson [0.722,1.000]）；报告 30–50 次独立 run 并给 Wilson CI。
- M5 L3 注册：feedback 约 10 场景 + confirmation ≥100，SPRT（H0 0.8/H1 0.9，α=0.05、β=0.2；Wald ASN 约 30@0.8、52@0.9，精确值用 DP 算）；若固定 n，30–50 只能报 CI，不能声称 ≥80% 下限。
- M6：20 组一半扰动→每条件至少 10 个；要分别支持 clean/shifted 结论需扩到 ≥40/条件，或只报总体 CI。安全 0/20 单侧 95% 上限 13.9%，0/30 为 9.5%，0/10 为 25.9%；安全声明用 Clopper-Pearson 并加 n。
- 消融：McNemar 精确检验 b=4 p=0.125、b=5 p=0.0625、b=6 p=0.031；20 对只能检测大效应。配对样本量取决于不一致率（约 76–469 对，不能笼统写“96 对”）；两比例 90% vs 80%（α=0.05、80% 功效）约 199/组；单样本对已知阈值约 90–100。

**基线**
- 随机/网格 DSL 搜索；人工同 DSL Oracle；无持久化（每次重生成）；检索式库 vs 固定/空库；LLM 生成 DSL 但不经 TAMP（直接执行）；Code-as-Policies（匹配 token/墙钟预算、同一 8 原语与 Safety Monitor）。
- 2×2 factorial：{LLM-generated, Oracle/random/retrieval} × {TAMP, direct execution}，再加 persistence on/off、validation on/off；预注册一个主对比，其余 Holm。
- Oracle 行必须说明是否走同一 TAMP、同一执行器、同一 L0–L3；否则不能隔离“固定库”与“生成”。

**留出集与预注册**
- M4 结束前用预注册生成器一次性生成 validation/ablation/M6 holdout，写 scene ID、seed、参数、SHA256；M6 holdout 封存到 M6，只跑一次。
- M5 的 prompt/日志/失败证据/技能库不得出现 holdout scene ID；M6 加载的技能版本在 M5 开始前预注册（固定某次 run，或评测每个 run 产物并报 run-level 分布，不挑最好）。
- 消融用独立 ablation set；写 1–2 页 analysis plan（主终点、样本量、统计方法、停止规则、版本冻结）并 hash。

**成本与复现**
- 报 tokens、USD（固定日期价格表）、每 run/每成功成本、硬预算；时间/token 同时报 mean/median/IQR/p95。
- pin MuJoCo/PDDLStream/FD/Menagerie 版本/commit、`image@sha256`、lockfile；记录 OS/CPU/GPU；LLM 用 exact snapshot ID、system_fingerprint、top_p、max_tokens、seed、tool schema/prompt hash、request ID；发布 system prompt/tool schema/原始响应或 hash。
- JSONL 日志 schema：run_id、scene_id、seed、git_commit、image_digest、model_snapshot、system_fingerprint、prompt_hash、request_id、domain_version、skill_version、plan、per_step、outcome、failure_type、tokens、USD、wall_time。
- MuJoCo 精确复现只在单一版本/同一架构内保证；跨版本/跨架构拒绝恢复。

## 五、建议新增/修改的里程碑与验收项

**M1**
- [ ] pin MuJoCo/PDDLStream/FD/Menagerie 版本/commit；Docker digest。
- [ ] 快照用 `mjSTATE_INTEGRATION`，`set_state()` 后 `mj_forward()`；验收改为“接触中快照→步进 K=200→恢复→重放 K 步→哈希逐位相等”，PHYSICS 做负对照。
- [ ] 重置用 `mj_resetDataKeyframe(home)` 并断言 ncon=0。
- [ ] `Graspable` 期望值：方块 true、圆盘 false；加 50/90/110 mm 圆柱与不可抓对照物。
- [ ] 接触参数读回：friction/solref/condim 与配置一致；0.4/0.8 写到双方或 `<pair>`。

**M2**
- [ ] 力矩执行器逐字段改造 + “命令 50 Nm 读到 50 Nm”单测。
- [ ] 按物体限值表；EstablishContact 阈值 0.3–0.5 N 或位移/速度守护。
- [ ] 最小安全监控加接触力/自碰撞/finger–table，或明确移到 M4 并从 M2 验收删除“超力”。
- [ ] 成功指标：最后原语后 T=2 s，InRegion 为真且无 `safety_stop`；20 场景标 smoke。

**M3**
- [ ] typed AST/JSON Schema；安全加载器；技能名/版本正则；`global_limits.yaml`。
- [ ] 谓词声明表（kind/polarity/effectable）；certified 只正前提、恰好绑定一个 stream、不进 effects。
- [ ] stream `:dom` + `Pose/Traj` 类型事实 + 每个 pose 参数 producer + L0 目标连通性检查。
- [ ] 采样器目录（enum/range/unit/default/输出/认证模板/失败码）。
- [ ] L2.5 near-miss + add/del/frame + effect precision/recall；`effect_tol ≤ 5 mm/5°`。
- [ ] 计划等价定义；注册表状态机 + 候选 hash + 原子写 + validated-only 强制。

**M4**
- [ ] 锁定硬件：标准指尖、标准安装、不得 3D 打印/旋转。
- [ ] 定义 Oracle 接触几何：开口、接触高度、两点间距；近侧两点推。
- [ ] 用仿真接触观测标定力阈值；验证分布写清扰动幅度。
- [ ] 生成并哈希 holdout；20 场景只作 smoke，不声称 90%。

**M5**
- [ ] feedback/confirmation 拆分；预注册修正协议（改 DSL 还是重生成、候选是否必须不同、是否重采样）。
- [ ] confirmation ≥100 + SPRT；或 35/35 才声称 ≥90%。
- [ ] 负例覆盖 L0/L1/L2/L3，报告假接受率。
- [ ] `diagnose_failure` 确定性规则；记录诊断混淆矩阵。
- [ ] run 定义：新进程 + 新库（仅 Pick/Place）+ 新 LLM 上下文 + `SeedSequence.spawn` 子流。
- [ ] episode/墙钟/USD 预算。

**M6**
- [ ] holdout 封印、只跑一次；技能版本规则预注册。
- [ ] in-scope 与 shifted 分开报告；加质量轴或缩窄 claim。
- [ ] Wilson CI；无功效则不设“≥80%”硬判据。
- [ ] 配对基线：方块、Oracle、无持久化、随机 DSL、检索式库。
- [ ] 消融独立集 + Holm；复现包。

**范围声明**
- [ ] §1.1/§2 明确“首版全状态可观测，指标为感知理想化上界”。
- [ ] pull 二选一：正式里程碑或后续扩展；删除“第二个生成任务”的模糊承诺。
- [ ] “分布式验证”改“并行批量仿真验证”；“物理可行性验证”改“仿真统计验证”。

## 六、参考文献

[1] C. R. Garrett, T. Lozano-Pérez, L. P. Kaelbling, T. Fox, “PDDLStream: Integrating Symbolic Planners and Blackbox Samplers via Optimistic Adaptive Planning,” IROS 2020. arXiv:1802.08705.
[2] M. Helmert, “The Fast Downward Planning System,” JAIR 26:191–246, 2006；Fast Downward exit codes, https://www.fast-downward.org/latest/documentation/exit-codes/.
[3] MuJoCo documentation: computation, modeling (contact parameters), XML reference. https://mujoco.readthedocs.io/.
[4] MuJoCo Menagerie, https://github.com/google-deepmind/mujoco_menagerie（Franka Panda 模型）.
[5] Franka Emika, Franka Hand Product Manual 1.2 EN（Travel Range 80 mm；指间距 25–105 mm；指尖可更换/旋转）. 本轮未独立复核.
[6] S. Kambhampati et al., “LLMs Can’t Plan, But Can Help Planning in LLM-Modulo Frameworks,” ICML 2024. arXiv:2402.01817.
[7] K. Valmeekam et al., “PlanBench: An Extensible Benchmark for Evaluating Large Language Models on Planning and Reasoning about Change,” NeurIPS 2023. arXiv:2206.10498.
[8] K. Stechly et al., “On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks,” ICLR 2025. arXiv:2402.08115.
[9] J. Liang et al., “Code as Policies: Language Model Programs for Embodied Control,” ICRA 2023. arXiv:2209.07753.
[10] G. Wang et al., “Voyager: An Open-Ended Embodied Agent with Large Language Models,” 2023. arXiv:2305.16291.
[11] K. Lin et al., “Text2Motion: From Natural Language Instructions to Feasible Plans,” ICRA 2023. arXiv:2301.11116.
[12] W. Curtis et al., “Trust the PRoC3S: Solving Long-Horizon Robotics Problems with LLMs and Constraint Satisfaction,” CoRL 2024. arXiv:2401.12253.
[13] T. Silver et al., “Learning Symbolic Operators for Task and Motion Planning,” IROS 2021. arXiv:2103.00589.
[14] L. Guan et al., “Leveraging Pre-trained Large Language Models to Construct and Utilize World Models for Model-based Task Planning,” NeurIPS 2023. arXiv:2305.14909.
[15] L. Wong et al., “Ada: Learning Adaptive Planning Representations with Natural Language Guidance,” ICLR 2024. arXiv:2312.08566.
[16] B. Liu et al., “LLM+P: Empowering Large Language Models with Optimal Planning Proficiency,” 2023. arXiv:2304.11477.
[17] J. Mendez-Mendez, “A Systematic Study of LLMs for TAMP with PDDLStream,” IROS 2026. arXiv:2510.00182.
[18] J. Zhou, Y. Hou, M. T. Mason, “Pushing Revisited: Differential Flatness, Trajectory Tracking, and Stabilization,” IJRR 38(12–13):1477–1489, 2019. DOI:10.1177/0278364919872532.
[19] A. Heins, A. P. Schoellig, “Force Push: Robust Single-Point Pushing with Force Feedback,” RA-L 2024. arXiv:2401.17517.
[20] C. Dwork et al., “The Reusable Holdout: Preserving Validity in Adaptive Data Analysis,” Science 349(6248):636–638, 2015.
[21] S. Kapoor, A. Narayanan, “Leakage and the Reproducibility Crisis in Machine-Learning-Based Science,” Patterns 4(9):100804, 2023.
[22] E. B. Wilson, “Probable Inference, the Law of Succession, and Statistical Inference,” JASA 22(158):209–212, 1927；C. J. Clopper, E. S. Pearson, Biometrika 26(4):404–413, 1934；A. Wald, “Sequential Tests of Statistical Hypotheses,” Annals of Mathematical Statistics 16(2):117–186, 1945.
[23] H. Tao et al., “ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI,” 2024. arXiv:2410.00425.
[24] S. James et al., “RLBench: The Robot Learning Benchmark & Learning Environment,” RA-L 2020. arXiv:1909.12271.
[25] C. Li et al., “BEHAVIOR-1K: A Benchmark for Embodied AI with 1,000 Everyday Activities and Realistic Simulation,” CoRL 2022. arXiv:2206.08619.
[26] S. Nasiriany et al., “RoboCasa: Large-Scale Simulation of Everyday Tasks for Generalist Robots,” 2024. arXiv:2406.02523.
[27] B. Liu et al., “LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning,” 2023. arXiv:2306.03310.
[28] ISO/TS 15066:2016；ISO 10218-1/-2:2025；ISO 13849-1；ISO 13850（真机阶段适用；首版纯仿真不构成安全认证）.
[29] OpenAI Cookbook, “Reproducible Outputs with the Seed Parameter,” https://developers.openai.com/cookbook/examples/reproducible_outputs_with_the_seed_parameter（seed 为 best effort，system_fingerprint 用于监测后端变化）.
[30] PDDLStream repository, commit 2c7d6f5 (2023-10-04), bundled Fast Downward 11e98c5；`pddlstream/algorithms/meta.py`、`refinement.py`、`focused.py`、`downward.py`. https://github.com/caelan/pddlstream.

† 待核实（不得直接引用）：LG-SAIL（Cheng et al., TMLR 2026）；Merler et al., “Coding Agents for Generalized TAMP,” arXiv 2026；LODGE（Kienle et al., 2025）；PDDL-ART（Kamale & Berenson, 2026）；AdaptPNP（Zhu et al., ICRA 2026）；CoRAL（Çiçek et al., RSS 2026）；Synergistic TAMP+RL（Liu et al., RA-L 2023）；SkillComposer（2026）；CaP-Agent0（2026）；NRTrans（IJCNN 2025）；ASPIRE（2026）；LLM-GROP（Zhang et al., IJRR 2025）.