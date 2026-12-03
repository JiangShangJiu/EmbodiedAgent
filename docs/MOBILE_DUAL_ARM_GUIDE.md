# 基于统一 TAMP 的移动双臂机器人自主操作系统扩展

本扩展在现有 `EmbodiedAgent` 双臂 MuJoCo + PDDLStream 平台基础上，新增 **全向移动双臂机器人平台（AGV + 2 × Franka Panda，17-DOF 全身动力学）**，并在**同一套统一 TAMP 规划、运动规划与 500 Hz 实时控制框架**下实现两个典型工业应用场景：

1. **场景一：移动双臂协同搬运**（多料箱、货架、托盘、暂存台与地面障碍物）
2. **场景二：移动双臂动态流水线上下料**（运动流水线、多工件、工位 A/B、缓存区、静止/移动动态抓取与异常在线重规划）

所有演示与测试均由 **PDDLStream + Fast Downward** 结合连续运动学/动力学/时空采样器自主生成与执行，**无任何硬编码动作序列，不依赖 VLA 模型**。

---

## 1. 统一三层解耦架构

| 层级 | 模块路径 | 核心职责与复用 | 解耦约束 |
| --- | --- | --- | --- |
| **仿真与世界模型层** | `src/embodied_agent/environment/mobile_dual_panda.py`<br>`src/embodied_agent/world_model/mobile_world.py` | 全向 AGV + 双 Menagerie Panda（复用 `_convert_arm_actuators_to_torque`、`_scale_gripper_force`、`mjSTATE_INTEGRATION` 确定性快照）；运动流水线 Coulomb 牵引物理；几何抓取模式判定（单臂/双臂）与工位/流水线谓词 | 独立于规划器与控制器 |
| **任务规划层（离散 TAMP）** | `src/embodied_agent/planning/mobile_tamp/domain.py`<br>`src/embodied_agent/planning/mobile_tamp/streams.py`<br>`src/embodied_agent/planning/mobile_tamp/planner.py` | 两大场景共享同一套 `MOBILE_DUAL_ARM_DOMAIN` 与 `UnifiedMobileTAMPPlanner`（复用 `StreamTracker` 与 `pddlstream_bridge`）；统一处理任务顺序、阻塞清理、左右臂分配、单/双臂抓取模式、底盘站位、下游优先时间约束、双臂并行宏动作融合（`parallel_dual_place`）与在线重规划 | `domain.py` 严格不导入 `mujoco` / `control` / `execution`（AST 测试校验） |
| **运动规划与预测层（连续规划）** | `src/embodied_agent/planning/mobile_motion/base_planner.py`<br>`src/embodied_agent/planning/mobile_motion/whole_body_ik.py`<br>`src/embodied_agent/planning/mobile_motion/whole_body_motion.py`<br>`src/embodied_agent/planning/mobile_motion/conveyor_predictor.py` | SE(2) 障碍物地图与清除度感知 A* 底盘路径规划；复用 `solve_arm_ik` 与 `solve_closed_chain_ik`，扩展 17-DOF 全身联合 IK 与闭链协同搬运轨迹规划；流水线工件 Alpha-Beta/Kalman 状态估计与静止/移动底盘时空可行性认证 | 仅向 TAMP 流与执行器提供连续认证与轨迹 |
| **500 Hz 实时控制与安全层** | `src/embodied_agent/control/mobile_whole_body.py`<br>`src/embodied_agent/safety/mobile_monitor.py`<br>`src/embodied_agent/execution/mobile_executor.py` | 全向底盘前馈+阻抗控制、复用 `JointImpedanceController` / `CartesianImpedanceController` / `estimate_bimanual_internal_force`、17-DOF DAQP 全身 QP 协调器（`p99 ≈ 0.26 ms << 2.0 ms`）、500 Hz 动态目标在线轨迹跟踪器、安全监控与闭环在线重规划执行器 | `control/mobile_whole_body.py` 严格不导入 `planning` / `execution`（AST 测试校验） |

---

## 2. 场景配置与典型能力

### 场景一：移动双臂协同搬运（`configs/scene_mobile_logistics.yaml`）

- **场景元素**：双层货架 `shelf_main`（`shelf_bay_1/2`）、蓝托盘 `pallet_main`（`pallet_slot_1/2`）、暂存台 `staging_table`（`staging_slot_1/2`）、中央地面障碍物 `obstacle_pillar_north` 与 `obstacle_barrier_mid`；双把手重型料箱 `crate_blue`、`crate_orange`（初始阻塞 `pallet_slot_1`）与紧凑包裹 `parcel_green`。
- **自主规划与执行验证**：
  - TAMP 自主推理出必须先用双臂将阻塞在 `pallet_slot_1` 上的 `crate_orange` 搬至 `pallet_slot_2`，再绕行障碍物将 `crate_blue` 从 `shelf_bay_1` 协同搬运至 `pallet_slot_1`，并对 `parcel_green` 自动选择单臂抓取放置至 `staging_slot_2`。
  - 修改目标（`crate_blue → staging_slot_1, parcel_green → pallet_slot_2`）后，同一规划器自动生成完全不同的 8 步计划，无需触碰 `crate_orange`。
  - 实测 500 Hz 物理指标：**最大料箱倾角 `1.57°`（< 5°），双臂闭链相对位姿最大误差 `4.18 mm / 0.92°`，17-DOF DAQP QP `p99 = 0.262 ms`，安全停机 `0`**。

### 场景二：移动双臂动态流水线上下料（`configs/scene_mobile_conveyor.yaml`）

- **场景元素**：4.4 m 运动流水线 `conveyor_main`（可实时调速 + 24 条动态视觉传送板条）、工位 `station_a` / `station_b`、双槽缓存台 `buffer_table`（`buffer_slot_1/2`）、运动工件 `wp_red`、`wp_blue`、`wp_amber` 与工位工件 `wp_teal`。
- **自主规划与执行验证**：
  - **静止底盘交替动态抓取 + 双臂同步并行放置 + 工位间转运**：下游优先时间顺序约束引导 PDDLStream 在同一最优站位先后以左臂动态抓取 `wp_blue`、右臂动态抓取 `wp_red`，随后一次移动至缓存台完成碰撞认证的双臂同步并行放置 `parallel_dual_place`，再完成 `station_a → station_b` 物料转运。
  - **异常检测 → 在线任务重规划 → 移动底盘行进间抓取 + 流水线出料回放**：在静止抓取接近阶段注入流水线提速异常（`0.10 → 0.165 m/s`），实时监控层立即捕获 `belt_speed_exceeds_stationary_limit` 并触发在线 TAMP 重规划；规划器自动切换为 `dynamic_pick_moving`（全向底盘匹配 `v_base == v_belt` 行进间动态抓取），随后同站位双臂交替完成 `station_a` 卸载与上料，并将 `wp_teal` 回放至运动流水线。
  - **抓空异常恢复**：自动化测试额外验证了注入物理抓空（`grasp_failed_on_conveyor`）后的闭环检测、在线重规划与恢复抓取。

---

## 3. 演示视频与数据产物

所有 MP4 均由真实 500 Hz MuJoCo 物理执行经 `MUJOCO_GL=egl` 离屏渲染生成（1280×720，30 fps，H.264 `yuv420p`）：

| 产物文件 | 说明 |
| --- | --- |
| [`artifacts/mobile_dual_arm/mobile_dual_arm_showcase.mp4`](../artifacts/mobile_dual_arm/mobile_dual_arm_showcase.mp4) | **主展示视频（完整合集）**：平台架构导览 + 场景一协同搬运 + 场景二动态流水线（静止/并行 + 异常重规划/移动抓取）+ 指标总结 |
| [`artifacts/mobile_dual_arm/scenario1_cooperative_transport.mp4`](../artifacts/mobile_dual_arm/scenario1_cooperative_transport.mp4) | 场景一完整演示（13 步自主规划，阻塞清理 + 双臂闭链避障搬运 + 单臂分拣） |
| [`artifacts/mobile_dual_arm/scenario1_reconfig_plan.mp4`](../artifacts/mobile_dual_arm/scenario1_reconfig_plan.mp4) | 场景一目标变更对照（8 步全新自主计划，验证无硬编码） |
| [`artifacts/mobile_dual_arm/scenario2_dynamic_conveyor.mp4`](../artifacts/mobile_dual_arm/scenario2_dynamic_conveyor.mp4) | 场景二完整演示（上：静止双臂交替动态抓取 + 并行放置 + 工位转运；下：提速异常 → 在线重规划 → 移动底盘追捕抓取 + 出料回放） |
| [`artifacts/mobile_dual_arm/planning_and_telemetry_summary.png`](../artifacts/mobile_dual_arm/planning_and_telemetry_summary.png) | 4 联定量分析图（避障轨迹、料箱倾角/闭链误差、动态追捕时空图、TAMP 求解时间与 QP 延迟） |
| [`artifacts/mobile_dual_arm/execution_report.json`](../artifacts/mobile_dual_arm/execution_report.json) | 结构化规划步骤与物理执行遥测报告 |

---

## 4. 复现命令

```bash
# 运行移动双臂专项自动化测试（12 项全流程物理 + AST 解耦 + 异常重规划测试）
/home/xiaomeng/anaconda3/bin/python -m pytest tests/test_mobile_dual_arm.py -v

# 运行全仓库回归测试（原有 89 项 + 新增 12 项 = 101 项）
/home/xiaomeng/anaconda3/bin/python -m pytest -q

# 一键重新渲染全部 4 个演示 MP4 视频与定量分析图表
MUJOCO_GL=egl /home/xiaomeng/anaconda3/bin/python scripts/render_mobile_demos.py --mode all
```
