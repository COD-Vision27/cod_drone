# 低成本轻量化无人机的强化学习自主导航方案

调研访问日期为 **2026-11-22（北京时间）**，适用于全文链接。本文核验公开规格、论文和 GitHub 源文件，并推导工程预算。没有接入用户的实物，没有运行第三方训练、SITL 或实飞。下文将厂商的板测、论文实飞、工程估算和本项目拟定验收值分别标注。

## 1. Executive Summary

**结论是有条件可行。** 先做固定高度、相对航点、可控光照下的静态绕障。推荐 **TideSense 板端双目视觉惯性里程计（Visual–Inertial Odometry，VIO）与低分辨率深度 → ARM 上的低维强化学习（Reinforcement Learning，RL）策略 → 独立限速和失效状态机 → PX4 速度闭环**。首飞从 0.3–0.5 m/s 开始，验收后再扩到 0.8–1.0 m/s。RL 直接选择横纵向速度和偏航角速度，负责向目标推进、选择绕障方向和调整通过时机。飞控负责稳定、执行限值和接管。

当前组合有三个必须先解决的约束。

1. 若 100 mm 指含桨外廓，四把 65 mm 桨无法按常规同平面 X 布局装入。若指 100 mm 对角电机轴距，无桨保护外廓约 136 × 136 mm，接插件、保护环和相机还需布局验证。
2. Orange Pi Zero 3W 是 Allwinner A733 板卡，Zero 3、Zero 2W 是另外两个 H618 型号。TideSense 联合模式确有板端同时运行 VIO 和深度的代码，但厂商一次 400 帧测试中的**有效配对率为 13.44 Hz**，深度接收为 20.04 Hz。该试验的视野纹理差，且暴露出计算跳帧，应复测观测质量、年龄和重连恢复。 [Armbian 板级识别](https://github.com/armbian/build/blob/main/config/boards/orangepizero3w.conf) · [TideSense 联合板测](https://github.com/HumpbackLab/tidesense/blob/16a064dc65df9bd06bd8b9948cd540bff3ecd5fd/scripts/vio-depth/VALIDATION.md)
3. M1103 KV8000、GF65MMS-2 和 2S 有原厂单电机台架数据支持。150 g 在静推上有希望，四电机负载、电压跌落、散热、重心和飞控混控余量会决定可用性能。2000 元可作为偏紧的机上 BOM 目标。夹具、遥控器、充电器、备件和训练主机需单列。 [T-Hobby 原厂曲线](https://www.t-hobby.com/products/m1103)

将 >2 m/s 按三项验收。净空直线是速度跟踪试验。静态绕障以有效视野、可测制动距离和漏检率放行。复杂动态场景还要覆盖侧向切入、遮挡和闭合速度，首期维持低速。若预算、150 g 和含桨 100 mm 均是硬上限，应更换桨与机架并重新定重量和续航指标。当前资料不能支持这些限制下交付全部功能。

## 2. 需求与运行边界

| 优先级 | 运行范围 | 可客观核对的交付 |
| --- | --- | --- |
| P0 | 封闭试验区、无人进入飞行区、光照和纹理可控、平整地面、固定飞行高度、起飞坐标系内指定航点 | 无云端、无外部定位输入完成到点和静态避障，RC 接管可随时中断，异常可停止推进或受控降落 |
| P1 | 已识别的可通行走廊、软质移动障碍、短程连续航点 | 近地光流与测距辅助，感知丢失及时收速，受限静态环境及净空直线可试验超过 2 m/s |
| P2 | 跨房间、重复访问、语义目标、复杂动态物体、变高度 | 按需增加地图、重定位、区域级子目标和视野覆盖，另定义操作域和验收 |
| 首期暂缓 | 完整稠密 SLAM、通用物体识别、全图视觉端到端训练、策略直接驱动电机 | P0 的瓶颈可用日志定位后，再决定是否承担这些模块的成本 |

地面训练及只读观测评估可以使用真值。实飞策略和飞控只能接收真实传感器经过估计的数据。外部相机、标尺或光学跟踪可在试验区独立记录真值，网络、进程与控制输入隔离。坐标目标、标志物识别与开放类别检测分别是任务输入、辅助定位和扩展感知三类需求。

## 3. 硬件规格核验

| 记录 | 公开证据与待确认项 | 上机前验证 |
| --- | --- | --- |
| **Orange Pi Zero 3W，4 GB** | A733 型号成立。Armbian 的板级配置指向 `sun60i-a733-orangepi-zero3w`。板卡规格转录为 64 位 Arm，2× Cortex-A76 最高约 2.0 GHz、6× Cortex-A55 最高约 1.79 GHz，PowerVR BXM-4-64、SoC 标称 3 TOPS NPU、4 GB 档、系列标称 LPDDR5-4800、USB-C 5 V/3 A、USB 3.x OTG，板约 65×32 mm、14 g。型号和频率有独立板级材料佐证。官方详情页本次抓取受限，**用户这块 4 GB 板的 DRAM 颗粒、通道/位宽、实设频率、CSI 口数量及引脚、GPU/NPU 驱动可用性及实际功耗待确认**。公开转录对 CSI 连接器数量的表述需与对应 PCB 原理图核对。5 V/3 A 是供电规格。 [官方详情入口](https://www.orangepi.org/html/hardWare/computerAndMicrocontrollers/details/Orange-Pi-Zero-3W.html) · [Armbian 配置](https://github.com/armbian/build/blob/main/config/boards/orangepizero3w.conf) · [板级频率与手册对照](https://github.com/wuclark/orangepi-zero3w-setup/blob/main/docs/reference/hardware.md) · [规格转录](https://www.cnx-software.com/2026/04/15/orange-pi-zero-3w-an-allwinner-a733-sbc-in-raspberry-pi-zero-form-factor/) | 拍正反丝印、PCB revision、DRAM 顶标、接头。读设备树、核数和各簇频率。测 USB host 枚举及满载电流和温度。 |
| **同名易混板** | Orange Pi Zero 3 / Zero 2W 为 H618、四核 Cortex-A53 约 1.5 GHz，Mali-G31 MP2，分别有 4 GB LPDDR4 档。其扩展排线不能按相机 CSI 使用。Radxa ZERO 3W 为 RK3566、四核 Cortex-A55，65×30 mm，22-pin 0.5 mm CSI。Radxa 文档列 Raspberry Pi Camera V2 IMX219。 [Orange Pi Zero 3 原厂手册备份](https://uelectronics.com/wp-content/uploads/2026/01/OrangePi_Zero3_H618_user-manual_v1.3.pdf) · [Orange Pi Zero 2W 产品](https://www.orangepi.org/html/hardWare/computerAndMicrocontrollers/details/Orange-Pi-Zero-2W.html) · [Radxa 规格](https://docs.radxa.com/en/zero/zero3) · [Radxa 相机支持](https://docs.radxa.com/en/zero/zero3/accessories/camera) | 若实物是 H618，重算资源预算并放弃直连 IMX219 计划。若为 Radxa，按相机 SKU、排线和 BSP 实测。 |
| **HumpbackLab TideSense** | SG2002 Linux Cortex-A53 板载运算，2× OV9281 全局快门，设计基线 50 mm，右目倒装 180°。SC7U22 IMU SPI 中断时间戳，常用 200 Hz、每 10 次中断触发一次双目约 20 Hz。USB RNDIS 网络，设备文档地址 192.168.123.99。裸重、实装重量、USB 峰值功耗、有效视场、出厂个体标定和实际版本待确认。 [产品资料](https://humpbacklab.com/en/tidesense.html) · [硬件和软件源](https://github.com/HumpbackLab/tidesense) · [在线文档](https://humpbacklab.com/online_docs/) | 记录上电电流、USB 重启、左右帧序列、有效数据率、外参和全温牵引测试。 |
| **MicoAir743v2-AIO-35A** | 型号成立。STM32H743VIH6 480 MHz、BMI088 + BMI270、SPL06、7 UART、36×36×8 mm、25.5×25.5 mm 安装孔距、10 g。Bluejay 四路 ESC，2–6S、DShot300/600。35 A/路受冷却影响。5 V BEC 2 A 可供接收机和轻传感器，另有标称 12 V BEC 2 A，2S 条件同步负载与稳压方式待核。飞控与上位机可走 MAVLink 2。官方支持 ArduPilot 4.6.0 起目标 `MicoAir743v2`，PX4 1.16.0 起目标 `micoair_h743-v2`，也列出 INAV、Betaflight、Skybrush。手册与旧产品页的 PWM 数量表述有差异，以当前 PCB 针脚图和实际映射为准。 [飞控手册](https://micoair.com/en/docs/flight-controller/micoair743-aio-series/micoair743v2-aio-35a-manual) · [PX4 板级源码 v1.16.0](https://github.com/PX4/PX4-Autopilot/tree/v1.16.0/boards/micoair/h743-v2) · [ArduPilot 板级定义](https://github.com/ArduPilot/ardupilot/tree/master/libraries/AP_HAL_ChibiOS/hwdef/MicoAir743v2) | 核对针脚、电平、飞控方向、接收机端口与实际固件。无桨验证通道、模式和电机次序。 |
| **微雪 IMX219-120** | Waveshare SKU 16579 为 Sony IMX219，8 MP、3280×2464、120°为对角视场，约 25×24 mm、F2.0、焦距 1.79 mm、MIPI CSI-2，滚动快门。厂商兼容列表未核实 Orange Pi Zero 3W 直连，**即插即用待确认**。CSI 存在只说明具备物理接口，仍需核对 pinout、电压、I²C、MCLK、lane 映射、设备树和 V4L2/ISP 驱动。 [微雪 SKU 规格](https://docs.waveshare.com/IMX219-X-Camera) · [厂商使用说明](https://www.waveshare.com/wiki/IMX219-120_Camera) | 执行 `media-ctl -p`、`v4l2-ctl --list-formats-ext`，连续抓帧、检验时间戳、曝光和实际视场。首期先不上机或用独立光流。 |
| **下视 ToF / 光流** | 原 ToF 没有型号。可选 MicoAir MTF-02P，厂商给出 21.6×16×6.5 mm、裸机 1.5 g、典型 5 V 40 mA、串口 MAVLink/Micolink/MSP。测距上限取决于表面反射和光照，产品页的 6 m 为特定条件。 [厂商规格](https://micoair.com/optical_range_sensor_mtf-02p/) · [接线和协议手册](https://micoair.com/en/docs/sensors/sensors/mtf-02-02p-sensors) | 首选垂直向下刚装、无遮挡。测试白/黑/反光地板、倾斜与低纹理光流，先观察质量和融合创新。典型高度范围 0.6–1.2 m 是试飞设定。 |
| **M1103 KV8000 + 65 mm 双叶 + 2S 450 mAh** | T-Motor 提供 KV8000 和 KV11000。8000 档原厂图表给出含线约 4.64 g，1.5 mm 轴，GF65MMS-2 配 2S 有静推曲线。Gemfan 有 65MMS-2 PC，采购要核验对应轮毂孔、正反桨。电池品牌、LiPo/LiHV、实际容量、持续电流、接头和质量待确认。 [T-Hobby 原厂图表](https://www.t-hobby.com/products/m1103) · [Gemfan 产品页](https://www.gemfanhobby.com/65mm-pc.html) | 同批电机和桨量轴径、测全组质量。电池记录化学体系、每节内阻、满充及负载电压、含接头重量。 |

### 3.1 TideSense 的输出与可选分工

| 模式 | 确认的输出 | 工程含义 |
| --- | --- | --- |
| 独立 SchurVINS | 源码支持 `/tidesense/pose`（`PoseStamped`，`T_odom_body`）和跟踪标记，约 20 Hz 图像校正、内部可 200 Hz IMU 预测。原生 DDS 可选发布双目 JPEG。 | 需测所选模式实际对外发布率。右目原始方向由标定和校正处理。JPEG 开启时测竞争。 [SchurVINS 文档](https://github.com/HumpbackLab/tidesense/tree/master/scripts/schurvins) · [原生 DDS](https://github.com/HumpbackLab/tidesense/tree/master/scripts/schurvins/native_dds) · [相机时间约定](https://github.com/HumpbackLab/tidesense/blob/master/scripts/schurvins/CAMERA.md) |
| 独立 depth / UVC | Depth-only 软件 StereoBM，16UC1 毫米，0 无效，默认 320×200，经 micro-ROS 提供深度和内参。UVC 模式是拼接的 1280×400 MJPEG，文档给出 40 Hz 图像、400 Hz IMU 的名义配置，JPEG 附带 IMU 样本，USB 复合设备可保留 RNDIS。 | 这些模式会占用相机资源。切换到 UVC 会改变频率和设备枚举，不能假定与联合模式叠加。 [Depth-only](https://github.com/HumpbackLab/tidesense/tree/master/scripts/depth) · [UVC 协议](https://github.com/HumpbackLab/tidesense/tree/master/scripts/uvc) |
| 联合模式，首选 | A53 SchurVINS 加 TPU 匹配。640×400 双目同步采集，深度 320×200，16UC1 毫米，`CameraInfo` 为校正后的虚拟相机。三话题同帧同时间戳。失跟时只发深度。源文件发布 `PoseStamped`、`Image` 和 `CameraInfo`；该模式没有对外 200 Hz 预测，也未见速度、协方差随这三话题输出。 | 先在电脑用 micro-ROS Agent 验证配对，然后移到 ARM。飞控融合姿态与速度。需要 VIO 质量枚举、时钟或协方差时，扩展适配层并验证字段含义。 [联合模式 README](https://github.com/HumpbackLab/tidesense/blob/16a064dc65df9bd06bd8b9948cd540bff3ecd5fd/scripts/vio-depth/README.md) · [实际发布源码](https://github.com/HumpbackLab/tidesense/blob/16a064dc65df9bd06bd8b9948cd540bff3ecd5fd/scripts/vio-depth/combined_ros.cpp) |

厂商联合测试最终参数下平均处理 45.16 ms，400 帧测试中 101 帧处理超 50 ms，原始序列跳 7 帧，接收端有效配对 268 组，深度采集间隔 P99 为 98.026 ms。它曾在 CPU 图像分支直接并行时只运行约 8 Hz。联合板测揭示的主要风险是**有效深度、定位跟踪与长尾延迟同时满足要求**。若纹理改善和调参后仍不合格，先用独立 VIO 验证 P0 定点，再尝试独立 VIO 加 DDS 双目 JPEG、ARM 上低帧率 ROI 匹配。若二者仍争抢，则考虑独立前视深度流或侧向测距扩充，按实测增加载荷。 [厂商联测和复现命令](https://github.com/HumpbackLab/tidesense/blob/16a064dc65df9bd06bd8b9948cd540bff3ecd5fd/scripts/vio-depth/VALIDATION.md)

### 3.2 首次台架核验顺序

先检查飞控、板卡、相机、电池与桨的实物铭牌。再用限流电源单独启动板卡，确认 USB、电源和相机连接，最后接飞控做无桨联测。建议保存以下探测及镜像资料。 `lsusb -t` 同时用于识别 TideSense 与 USB 相机是否共享控制器。

```bash
tr '\000' '\n' </proc/device-tree/model
tr '\000' '\n' </proc/device-tree/compatible
uname -a
lscpu
lscpu -e=CPU,CORE,MAXMHZ
cat /proc/meminfo
lsusb -t
ip -br link
media-ctl -p
v4l2-ctl --list-devices
```

设备镜像/Kconfig、已装内核、BSP 版本、设备树、相机标定文件和硬件照片应与试验记录同批归档。用兼容串口电平和共地连接，避免经调试 USB 反向供电。TideSense 硬件发布注明 CC BY-NC-SA 4.0，软件组件及子模块按各自许可核验。 [TideSense 许可与构建说明](https://github.com/HumpbackLab/tidesense)

## 4. GitHub 项目与论文对照

证据记号采用 **R**（README、项目页面或作者自报）、**C**（实际读到源码或跟踪到提交中的文件）、**P**（原论文实机实验）、**X**（本项目独立复现）。本节未产生 X；训练入口和 checkpoint 的存在与从零成功训练是两个验收项。审查过所列项目的默认分支快照、文件树与相关源文件，维护线索以该次读取的 HEAD 日期为准，活跃状态仅指近期有提交。资产、权重和子项目的许可需单独核对。可复现性等级综合入口、依赖锁定、权重和测试范围。资源列给出公开要求或标注待测，未把地面 GPU 需求计入板端。

| 项目与许可、审查快照 | 算法、观测 → 动作、仿真和训练 | 权重、实机验证与部署资源 | 可复现性 / 匹配度 |
| --- | --- | --- | --- |
| [Zhefan-Xu/NavRL](https://github.com/Zhefan-Xu/NavRL)，MIT，`3725bcc`，2025-07 | PPO，静态射线、机体/目标状态、动态障碍特征 → 局部连续速度；Isaac Sim / Orbit，GPU 批量训练，ROS1/2 部署。quick demo 用 36×4 静态射线、最多 5 个动态目标特征，2D demo 只取平面速度。C [训练环境](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/isaac-training/training/scripts/env.py) · [轻量演示](https://github.com/Zhefan-Xu/NavRL/tree/3725bcc2e7c1be4ecf1455d922299ae85042603a/quick-demos) | C 有权重；P 作者有静态、动态障碍的实飞与零样本迁移。论文实机用 D435i + LiDAR 惯性里程计和 Jetson Orin NX，报告静态感知 15 ms、动态感知 27 ms、策略 7 ms、保护 16 ms，各模块数值需分别看待。README 的 1024 环境示例要求 RTX 4090。完整栈在本 ARM 的 RAM、Hz 待测。 [论文及实验](https://arxiv.org/abs/2409.15634) | 高 / 高，尤其是观测抽象和动态验证 |
| [TianAn2411/UAV-obstacle_avoidance](https://github.com/TianAn2411/UAV-obstacle_avoidance)，MIT，`0b200e5`，2026-07 | PPO，`3×84×84` 深度派生张量加 31 维机体状态 → 机体速度三轴 + yaw rate。C SB3、CNN+MLP、阶段训练、ROS 2 / Gazebo 与 PX4 SITL。实际默认训练路径按 Gazebo 核查。 [训练入口](https://github.com/TianAn2411/UAV-obstacle_avoidance/blob/0b200e54e04ee37f2f53a2258b6a2e353d2fbebd/train.py) · [动作代码](https://github.com/TianAn2411/UAV-obstacle_avoidance/blob/0b200e54e04ee37f2f53a2258b6a2e353d2fbebd/envs/manager/action_manager.py) | C 训练及保存代码，快照无跟踪的策略二进制；R 面向 Sim2Real，实机无法确认。地面需 ROS 2 / Gazebo / Torch 和子模块，未给机载 CPU/RAM、整链 Hz。 | 中 / 高，适合设计 PX4 SITL 迁移与动作测试 |
| [shinnew9/ReinforcementLearning-BasedDroneFlightControl](https://github.com/shinnew9/ReinforcementLearning-BasedDroneFlightControl)，未见许可，`d128751`，2025-12 | CNN PPO，AirSim 相机像素（环境代码同时请求 RGB、Depth，深度亦进入避障相关逻辑）→ 9 个离散机体系速度动作；AirSim Blocks、训练及回放脚本。 [环境源码](https://github.com/shinnew9/ReinforcementLearning-BasedDroneFlightControl/blob/d128751610768c059a9482a0bec53ba548ba5ed9/scripts/airsim_env.py) | C 跟踪了 `saved_policy/ppo_navigation_policy.zip`，README 中的 `best_model.zip` 表述与此路径有差异。C 指令 API 使用 1 秒 duration，训练报告为仿真。无实机证据与 ARM 吞吐数据。 | 中 / 低，适合对照视觉仿真与控制周期差异 |
| [h4tice/uav-morl](https://github.com/h4tice/uav-morl)，未见许可，`90d330e`，2026-07 | PPO/SAC/TD3，43 维射线历史、相对目标和状态、能量及偏好 → 三维加速度；Gymnasium 简化动力学、偏好条件化训练。源有训练/评估与环境代码。 [环境](https://github.com/h4tice/uav-morl/blob/90d330e8b70400a9119a8481479bc7448d558889/uav-morl/src/envs/uav_env.py) | C 未见跟踪权重，R 结果含 CPU 可运行和可选 GPU。README 的 SAC/TD3 与 PPO 使用不同步数和种子数。实机无法确认，机载频率与内存待测。 | 中 / 中，适合连续动作和多目标消融参照 |
| [Nathanielneil/drone_rl_airsim](https://github.com/Nathanielneil/drone_rl_airsim)，README MIT 徽标，审查树未见对应 LICENSE，`8a74bb1`，2025-09 | SAC/TD3/PPO，另有 HAC、HIRO、Options、FuN。算法间观测接口不同，HAC 等变体通过 AirSim 目标条件状态输出高层子目标与低层连续控制，含状态适配和训练测试代码。 [HAC 实现及同级环境代码](https://github.com/Nathanielneil/drone_rl_airsim/tree/8a74bb1629d493c1e68ac61d4143872e0318f58c/src/algorithms/hierarchical/hierarchical_rl) | R 目录说明提到训练模型，审查未见跟踪的 `.pt/.pth/.zip`。Windows 10/AirSim 1.8.1/CUDA 为作者优化基线，整套运行、ARM、实飞均未确认。 | 低 / 中，参考分层的接口和子目标回放 |
| [GhaidaCS/vision-navigation-rl](https://github.com/GhaidaCS/vision-navigation-rl)，未见许可，`65a1cbc`，2026-07 | PPO 端到端 CNN，RGB/Depth 三帧加 8 维相对目标及状态 → 前飞速度和偏航速率，模拟固定高度；Isaac Lab 随机柱体。C [速度/PID 接口](https://github.com/GhaidaCS/vision-navigation-rl/blob/65a1cbca2f897c17143edaca49be031a41c972fe/drone/drone_env.py) | C 有训练入口，未见跟踪权重。R 云 GPU 64 并行环境，记录有碰撞率平台期，实机尚无证据，ARM 性能未知。 | 中 / 中，视觉方案 A 的仿真实现 |
| [tudelft/mavrl](https://github.com/tudelft/mavrl)，未见仓级许可，`813b887`，2025-10 | PPO + VAE/LSTM，历史深度潜变量与状态 → 机体系加速度和偏航率，AvoidBench/Unity，初始 PPO→采集→训练表示→重训 PPO。 [训练入口](https://github.com/tudelft/mavrl/blob/813b8875ba00c838e08286a3f8518c6167546f74/train_policy.py) | C 有跟踪的策略权重，4TU 提供 VAE/LSTM/策略与场景。P 实机使用 D435i、Jetson Xavier NX 和 OptiTrack 状态，迁移前微调潜变量。上游依赖 ROS/Unity，ARM CPU 单独推理、RAM 和整链速率待测。 [论文实机章节](https://arxiv.org/abs/2402.08381) · [训练资产](https://doi.org/10.4121/A21231B6-F867-40DF-962D-27F9DC25F57A) | 中 / 中，适合变速与时序感知对照 |
| [honghongdev/camerl-release](https://github.com/honghongdev/camerl-release)，未见许可，`af44de1`，2026-09 | CaMeRL，PPO 配 Collision-Aware VAE 与 LSTM，深度与状态 → 加速度，MPC 再换算角速度与推力，Flightmare/AvoidBench 场景。C 分阶段训练、采集、潜变量/时序训练和测试入口。 [策略训练](https://github.com/honghongdev/camerl-release/blob/af44de103b743d7a521df2fc434ec096b4c7c4c6/train_policy.py) · [论文](https://arxiv.org/abs/2605.14810) | C 权重路径主要由训练生成，审查树无跟踪预训练文件。P 250 mm 机体、D435、Jetson Orin NX、Pixhawk 6C mini，感知表示在真实深度上微调后迁移策略。论文 Orin NX 推理最高约 15 Hz，实际策略 10 Hz，MPC 100 Hz。ARM CPU 独占和长尾待测。 | 中 / 中，参考视觉序列、无效区域和微调方法 |
| [uzh-rpg/agile_autonomy](https://github.com/uzh-rpg/agile_autonomy)，GPL-3.0，`958c0d2`，2023-01 | 特权专家模仿（DAgger）。深度、状态与目标方向 → 多候选短轨迹，再由跟踪器执行。Flightmare/Unity、ROS1、TensorFlow 2.4。 [DAgger 源码](https://github.com/uzh-rpg/agile_autonomy/blob/958c0d22e11d28a4d73b627029cf62ef1a1a95ab/planner_learning/dagger_training.py) | R 预训练和数据下载、推理至少 15 Hz，CPU 需满足速率。P 真实双目林地和室内高速验证，硬件和感知能力有差异。依赖较旧，ARM 无已核查实时基准。 [论文](https://doi.org/10.1126/SCIROBOTICS.ABG5810) · [数据与代码归档](https://doi.org/10.5281/zenodo.5517791) | 中 / 中，作为深度与训练迁移基线 |
| [Qianzhong-Chen/grad_nav](https://github.com/Qianzhong-Chen/grad_nav)，NVIDIA DiffRL 研究/评估许可含非商业限制，`95218ab`，2026-07 | 可微物理、BPTT、PPO 对照及视觉语言模型变体。点云/3DGS 重建作环境，观测依任务配置含状态与视觉/语义，长轨迹任务输出四维机体角速率与集体推力。 [长轨迹源码](https://github.com/Qianzhong-Chen/grad_nav/blob/95218abe9a5d355519cdaab78d915365303066fe/envs/drone_long_traj.py) · [环境与任务](https://github.com/Qianzhong-Chen/grad_nav/tree/95218abe9a5d355519cdaab78d915365303066fe/envs) · [许可](https://github.com/Qianzhong-Chen/grad_nav/blob/95218abe9a5d355519cdaab78d915365303066fe/LICENSE.md) | C 训练、测试脚本和数据入口，可搜索已有训练产物，审查树无跟踪权重。地面 PyTorch/Nerfstudio/gsplat 栈依赖 GPU；与审查快照对应的实飞机载代码及 ARM 频率无法确认。 | 中 / 低，长时域对照，直接复用成本高 |
| [Berketunc/AviationSim](https://github.com/Berketunc/AviationSim)，未见许可，`19b23ed`，2026-08 | 残差 PPO，20/22 维目标、速度、最近柱体几何和经典速度参考 → XY 速度或速度修正。Isaac Lab 训练，Gazebo Harmonic/PX4 SITL 迁移，ROS 2 + MAVSDK。仓内传统栈用 LiDAR/OctoMap/A*，与独立 PPO 做对照。 [学习说明](https://github.com/Berketunc/AviationSim/blob/19b23ed7b0061288997c6bd69bbef7a22be77972/oa_rl/README.md) · [部署策略源码](https://github.com/Berketunc/AviationSim/blob/19b23ed7b0061288997c6bd69bbef7a22be77972/precision_landing_ws/src/oa_control/oa_control/residual_policy.py) | C 跟踪了 TorchScript/NPZ 导出策略及模拟迁移日志，原始训练 checkpoint 需按说明获取或重建。R Isaac 8192 环境示例用 GPU，实机无法确认。CPU 轻量策略有代码，整链 ARM 性能未知。 | 中 / 中，借鉴故障与对照评估结构 |
| [formiat/px4-ros2-drone-nav](https://github.com/formiat/px4-ros2-drone-nav)，MIT，`710c6b9`，2026-11 | 传统 VIO/LIO、地图与 GPU MPPI，深度/点云/里程计 → PX4 局部运动命令，ROS 2 与 Gazebo Harmonic，仿真场景和故障回归。无需训练权重。 [源树和运行入口](https://github.com/formiat/px4-ros2-drone-nav/tree/710c6b92e7d4d8650a1d9dda14cd709ff548170c) | R 速度与验收跑次来自 SITL。C 有相机故障、时钟、控制接口测试，GPU 规划资源与本机规格不匹配。实机未验证。 | 中 / 中，参考相机＋飞控的测试方法 |
| [learnsyslab/gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones)，MIT，`781e434`，2026-11 | PyBullet，提供位置/速度等状态、视觉入口、RPM/速度等动作包装及 SB3 PPO 悬停示例，包含 Crazyflie 参数与本地控制器。 [环境](https://github.com/learnsyslab/gym-pybullet-drones/tree/781e4340fd1a83d643ae8f874b9ec0172d0a99d3/gym_pybullet_drones/envs) · [PPO 示例](https://github.com/learnsyslab/gym-pybullet-drones/blob/781e4340fd1a83d643ae8f874b9ec0172d0a99d3/gym_pybullet_drones/examples/learn.py) | C 有运行测试和训练/回放入口，示例是在仿真生成模型；本仓视觉避障实飞未验证。无渲染 CPU 可做首期训练，ARM 只需部署 actor。 | 高 / 高，适合动力学和训练入口 |
| [rl-tools/rl-tools](https://github.com/rl-tools/rl-tools)，MIT，`b32d998`，审查提交 2026-03 | 头文件 C++，SAC/TD3/PPO；附四旋翼状态→低层控制示例及 CPU/CUDA 训练，具备嵌入式导出和推理参考。 [库的审查快照](https://github.com/rl-tools/rl-tools/tree/b32d9985c65a5e098a6bbf190fd994962d288b99) · [JMLR 实验](https://www.jmlr.org/papers/volume25/24-0248/24-0248.pdf) | P 展示 MCU 上 RL 运算，相关飞行项目是低层控制。该仓无本任务所需视觉导航权重，ARM 实时可行性的定量值需要实测。 | 高 / 中，适合部署方式对照 |

另有几项原始研究直接影响设计。Dutta 等用双目深度潜变量、VIO 与速度接口实现户外实飞并跨平台迁移。论文的 Jetson AGX Xavier 链路从采集到发送命令约 12 Hz，可参考其低维编码、时延和控制定义，未将其列为已核实可复用仓库。CAD2RL 展示单目端到端实飞的早期证据，说明学习感知有可行性，同时必须形成与训练环境一致的失效边界。室内课程学习工作适合作为由空场到拥挤场景的设计依据。 [Dutta 等论文](https://www-video.eecs.berkeley.edu/papers/RAL2025.pdf) · [CAD2RL](https://arxiv.org/abs/1611.04201) · [室内路径课程学习](https://arxiv.org/abs/2108.09986)

**推荐三个基础项目。** 第一，用 **gym-pybullet-drones** 的 `BaseAviary`、`VelocityAviary`、PPO 入口与 deterministic replay 方式搭建可执行地面环境，自建 150 g 模型、FoV 射线和估计器包装。第二，用 **NavRL** 的 `quick-demos/agent.py` 和 `isaac-training/training/scripts/env.py` 对照目标坐标、静动态输入结构、PPO 评价及速度输出，先移植观测设计与验证方法，重新训练权重以匹配前视盲区。第三，用 **TianAn2411** 的 `action_manager.py`、时延随机化和飞控重置思想构建 SITL 回归，选择可独立复用的 MIT 代码并核对子模块许可。姿态/速度对齐、视野置信度、恢复状态机、ARM 进程及实飞验证需自行开发。

## 5. RL 主导的三个候选架构

| 架构 | 导航决策与传感 | 训练/算力/实时 | Sim2Real、安全与扩展 |
| --- | --- | --- | --- |
| **A 端到端视觉 RL** | 多帧 RGB/双目与目标、惯性或姿态，视觉编码器和策略共同从输入生成速度或短轨迹。 | CNN 和时序网络的推理、内存搬运、模拟渲染开销大；训练学习目标和几何会争用样本。 | 对曝光、纹理和相机管线差异敏感。仍需独立测距护栏。能扩展语义，但定位问题难诊断。 |
| **B 视觉感知 + VIO + RL** | 视觉输出低维扇区距离、有效性，VIO+飞控估计状态；策略输出完整局部运动决策。显式短期记忆。 | 先从 CPU 解析观测环境训练。机载 MLP 开销小，感知长尾可单独计量。 | 可复用标定、日志与飞控，按传感器误差随机化。对超出前视、拓扑死胡同需要扫视或高层探索。**首版采用 B 加确定性安全约束。** |
| **C 分层 RL + 视觉 + 安全控制器** | 高层 0.5–2 Hz 决定子目标、绕行侧、探索或返回已知点，底层 20 Hz 从局部感知生成速度。 | 两套奖励与终止逻辑，需训练跨层交互；高层加入记忆或拓扑图后算量仍可控制。 | 支持多房间、重复访问与绕开 U 形障碍。需要验证子目标可达性和高层切换；高层失效可回退 B 的短程任务。 |

短程连续控制中的反复观测、绕开遮挡和向子目标收敛，构成**隐式局部滚动规划**，MVP 可省去显式几何路径。考核时记录原始策略与最终动作，比较直接指向目标的策略、仅安全停止、项目 RL 三种在相同感知与保护条件下的成功率、干预率、通过时间和最小距离。安全层可削减幅度、清零或移交飞控，导航过程中选择绕行侧和通过时机由 RL 决定。

VIO 给出局部连续轨迹，其平移和航向可能累积漂移。固定起飞参考系内，若短程重复路线的目标误差小于任务容差，VIO 已足以支持航点。跨房间、超出短程漂移预算、需重复访问同一物理目标或需要从重启中恢复时，加稀疏拓扑图和重定位（Relocalization），例如已标定 AprilTag 锚点或回环检测。将 `map→odom` 修正与连续给飞控的 `odom→body` 分开，帧跳变触发暂停及目标重投影。

在已知图上，A*/Dijkstra 可提供远端候选连通点作为高层辅助及对照。未知图先维护近场占据/时间戳与少量关键帧（开始可只记录已走点），将看得到的边界或回退点交给高层策略选择。未知环境的仅前视短记忆无法保证完备探索或全局最短。建议先通过 U 形与侧向开口基准判断是否需要 C，后续用拓扑记忆和分层策略学习子任务，保留导航控制权。

前视不必计算全分辨率稠密深度。可选低分辨率 ROI 视差、带置信度的稀疏匹配点、或投影进有高度带的局部占据栅格。VIO 特征专为跟踪静态纹理，边缘、平面、薄杆可能缺点。采样稀疏时把未覆盖的扇区传给策略和安全层，并保留能检测细物体的独立小 ROI。低维距离、有效率、闭合速度和状态足以先运行 MLP。全尺寸 RGB 与 CNN 留给后续语义识别或视觉瓶颈已量化的场景。MVP 的目标是任务坐标；后续选标志物 `tag ID + 相对位姿 + 置信度`，识别链 5–10 Hz 且不阻塞导航。开放类别识别需要独立数据、训练和误检验收。

## 6. 可实施的强化学习设计

### 6.1 观测与动作契约

策略在 `B_h` 机头航向对齐、水平且向上为正的局部坐标中工作。每周期构造按固定顺序排列的 100 个 FP32 数。距离首先由深度反投影为米制三维点并按外参、采集时姿态投到该水平系。设定 12 个水平扇区 × 2 个高度带，水平角边界由共同视场定义，高度带覆盖整机扫掠体及垂直安全余量。扇区距离用通过连通簇置信度检验的保守近分位值提取，安全层另外处理任何可信近点和跨帧快速出现的细障碍。记录有效证据比例、相邻帧差和未知区域；少量散点、地面和无纹理区域单独评估。

| 索引，含首尾 | 维数 | 内容和实机量测 | 归一化初值 |
| --- | ---: | --- | --- |
| 0–3 | 4 | 在当前估计位置和航向下，指定航点的三维相对向量、水平距离 | 米制相对量分别按 `5,5,2,5 m` 缩放裁剪 |
| 4–12 | 9 | 飞控融合后的机体航向系速度 3、单位重力在机体系分量 3、IMU/飞控角速度 3 | 速度 / 3 m/s，重力为单位向量，角速度 / 4 rad/s |
| 13–14 | 2 | 下视 ToF 或可信飞控高度估计，垂向速度 | 高度 / 2 m，垂速 / 1 m/s |
| 15–20 | 6 | 过去两个周期的最终执行动作，包括保护层干预后的动作 | 逆动作缩放后截断，初始 0 |
| 21–25 | 5 | pose/深度/高度是否有效三个值，pose 和深度年龄两个值 | 布尔 0/1，年龄 / 0.25 s，截到 [0,1] |
| 26–27 | 2 | 飞控位置和速度的有效精度指标，例如 EPH/EVH 或由标定转成标准差 | 分别 / 1 m 和 1 m/s，来源不可用时用上限并置对应无效 |
| 28–75 | 48 | 24 扇区的距离与有效标记，先距离再标记。联合 VIO 和深度同帧匹配以序号或时间戳为准 | 距离裁剪至 0–3 m 后 / 3，无效置 0，标记表示当前证据 |
| 76–99 | 24 | 12 水平扇区闭合速度与有效标记，先速度再标记 | 自运动补偿后稳定匹配的距离变化，取接近为正 / 3 m/s。无匹配置 0 且无效 |

光流进入飞控估计。首期不用光流像素作为策略输入。高度无量测、原始 VIO 时刻无协方差和机载日志中位置精度未知时，按各自的有效标记处理。高频姿态可用插值，传播只在小的已验证时间窗内发生。保留上一组有物理时间戳的扇区，在共同坐标系内对齐后估闭合速率，避免仅因转头就报告障碍物在运动。首期静态阶段允许闭合速度掩码大部分为零。

模拟策略使用与实机同一个打包、裁剪、签名及掩码约定。可把真值用于判定碰撞、构造有噪声的量测、计算奖励或可选特权 critic。训练时先用估计器包装输出带估计偏置/漂移、掉帧、缓冲年龄及复位的 `State`。进入双目阶段以校正图和实机深度算法重放检查观测分布。飞控估计的姿态、速度和当前任务原点才进入 actor。需要更长历史时先对照堆叠 2–3 个过去观测，再试 Recurrent PPO 并管理回合终止、定位重置与重连时的隐状态。

| 动作候选 | 工程利弊 |
| --- | --- |
| 航向对齐机体系速度 | 与局部视野和相对目标一致，稳健复用飞控速度与姿态环。矢量受 FoV 和加速度约束。选为首版。 |
| 世界/导航系速度 | 接口清晰且易于混控，直接作为学习动作会引入航向与环境朝向相关性；作为适配器输出合适。 |
| 加速度 | 更直接描述制动，需更准确的延迟、控制器实现和分配约束，后续做实验对比。 |
| 角速度、姿态 | 响应快，需自行控制平移、姿态角和垂向推力，迁移时对动力与振动更敏感。yaw rate 可作为速度动作的辅助分量。 |
| 电机推力 | 执行层低阶，约束多，飞控稳定与保护难保持独立。本任务首期交由飞控。 |
| 局部航点 | 平滑，便于高层多步决策，近障动态处置还要有高频局部策略。用于 C 的高层。 |

**首版连续 3 维** `[v_forward, v_left, yaw_rate_up]`。归一化 `[-1,1]` 映射后首飞分别限 0.5 m/s 的前进分量、0.25 m/s 横移、±0.6 rad/s 偏航，水平合速度另限 0.5 m/s。后退默认按 0 m/s，前向分量使用 `clip(a[0],0,1)`，零命令对应制停。横移仅在扫掠体有有效观测时开放。高度由独立控制器捕获 `z_ref`，用 `v_z=clip(k_z(z_ref-z), ±0.25 m/s)` 或验证过的飞控混合位置/速度接口实现。策略目标 20 Hz，保护与 MAVLink 发布 50 Hz，过期动作失效。逐阶段升限至静态 0.8–1.0 m/s，净空或已验证静态路线的高速档 2.2 m/s 单独且限域开启。设定速度转换前先按保护层约束。 [PX4 Offboard](https://docs.px4.io/v1.16/en/flight_modes/offboard) · [ArduPilot Guided 指令](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html)

### 6.2 奖励、终止与防投机

取 `dt=0.05 s`，仿真控制周期内实际应用安全层输出。定义 `Φ(s)=-clip(剩余路程/5 m,0,2)`。空场与一般场景取相对目标距离，复杂场景可用训练环境内部的安全可达最短距离帮助识别需先绕远的情况，演员观测仍只用估计状态。真正 terminal 的势设 0，时间截断保留 bootstrap。终止奖励按优先级碰撞/越界、到达、持续故障/超时计算，相同时间命中冲突时以碰撞为准。以下初值用于实验校准。

```text
r = 4 * (gamma * Phi_next - Phi_now)
    + 10 * arrived - 25 * crash_or_out_of_bounds - 4 * forced_end
    - dt * (0.10 + 0.10 * norm(v_xy)
            + 0.8 * clearance_cost + 0.10 * power_proxy
            + 0.20 * tilt_and_rate_cost + 0.60 * stale_moving_cost)
    - 0.04 * norm(a_exec - a_exec_prev)^2
    - 0.03 * gate_intervened
```

- `clearance_cost` 为最近障碍落入目标净距时的有界平方惩罚。净距采用从桨扫掠外缘算起的真值评估，例如训练初值 0.25 m，速度提高后使用制动包络。每秒行程代价抑制绕圈，时间代价抑制原地停留。用目标距离 <0.25 m、速度 <0.25 m/s 持续 0.5 s 判达，给成功只发一次奖励。
- `power_proxy` 首期用归一化平方速度/加速度或总推力代理，实测获得电压电流后校准。姿态与角速度代价仅在超过正常机动范围时显著增长。记录偏航翻转次数和 jerk。用 `dt` 标定惩罚，换周期重新检查量级。
- `stale_moving_cost` 仅惩罚观测无效时的非零移动，不因无法避免的传感器掉线负奖静止。连续丢失→超时结束，存故障原因。正常到达、故障停止和超时分开统计。随机强制故障不能成为获得到达奖励的方式。
- 分别记录原动作、限幅动作和实际姿态速度。安全干预长时间过多的策略退回训练或修复数据，避免在训练中让策略持续请求危险动作然后依赖保护层。碰撞支配目标速度奖励。通过 APF/指向目标/仅停三条评价对照检查停滞和抖动。 [Potential-Based Reward Shaping 原论文](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)

### 6.3 算法与可重复训练基线

| 算法 | 训练特性 | 板端、迁移及取舍 |
| --- | --- | --- |
| PPO | On-policy，利用并行环境稳定采样；重用次数有限。连续高斯头，容易与固定周期、故障保护共同训练。 | 只导出确定性 actor。短期记忆的低维策略作为主线。 |
| SAC | Off-policy replay、双 Q、最大熵，CPU 慢仿真时通常更省环境样本；旧分布数据和重随机化阶段交互要管理。 | 确定性 `tanh(mean)`，重放和 critic 留地面；固定低并行预算下做对照。 |
| TD3 | Off-policy、延迟 actor 更新、目标平滑；探索噪声及奖励尺度需要调参。 | 单 actor 计算与 PPO 同级。适合做连续动作基线。 |
| Recurrent PPO | LSTM/GRU 用于部分可观测与遮挡。要求按时间展开序列，训练/批处理与复位更复杂。 | 增加隐状态和导出验证。仅在历史交叉测试有明显收益时上机。 |
| 模仿/特权学习 | 训练用专家轨迹、可见环境或教师策略改善探索；可接 PPO 微调。 | 只发布 actor。作为在 U 形、密集障碍难收敛时的训练选项。 |

首版用 SB3 PPO `100→64→64→3`，隐藏层 tanh。采用 SB3 默认高斯策略语义时，导出确定性 mean 后按训练时相同规则截断 `[-1,1]` 并做动作缩放。初值 `lr=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, n_steps=512, batch_size=256, n_epochs=10`；8 并行环境每次 4096 步，固定至少 3 个训练种子（例如 17/43/91），每阶段先给 0.5–2M 步探索预算。场景困难时报告实际训练吞吐、总步数和失效分布。归一化建议使用上述固定比例，使用学习统计时冻结，并将均值、方差、剪裁与权重一起版本化。网络含 10,819 个参数，FP32 权重约 42.3 KiB，每次约 10,688 MAC，20 Hz 约 0.214 M MAC/s。先比较 ARM CPU 的 FP32 单线程 C++ 或 ONNX Runtime，以一致性与 P99 为依据。 [PPO 原论文](https://arxiv.org/abs/1707.06347) · [SAC 原论文](https://arxiv.org/abs/1801.01290) · [TD3 原论文](https://arxiv.org/abs/1802.09477) · [SB3 导出](https://stable-baselines3.readthedocs.io/en/master/guide/export.html)

### 6.4 课程学习门槛

以下门槛为工程目标。每阶段用留出的不同地图、种子、光照和初始航向评估，各训练种子至少 200 个回合。按场景分层报告成功、碰撞、干预、最小距离、时长和中位路径长度，附 Wilson 区间、种子间方差与失败录像。各阶段需保留前级门槛，失败回退到上一阶段并缩小当前难度。

| 阶段 | 环境与训练目标 | 进入下一阶段的建议条件 |
| --- | --- | --- |
| 1 空场 | 固定高度，目标距离 1–4 m，航向随机，速度迟滞与轻微估计噪声 | 目标成功 ≥95%，最终误差 P95 ≤0.30 m，超调越界 0 |
| 2 静态单绕/多绕 | 同 FoV 射线、遮挡，柱/墙与角点，目标可达，任务速度 0.5–0.8 m/s | 成功 ≥90%，碰撞 ≤2%，路径中位数 ≤安全最短路的 1.5 倍，且优于只停基线 |
| 3 狭通道 | 更密静障、偏置狭门、U 形与盲侧通路，净宽由实际扫掠宽加余量导出 | 已标注可视可通行子集成功 ≥85%、碰撞 ≤2%；拓扑/盲区场景报告安全退出率 ≥95% |
| 4 动态 | 仿真中减速让行、侧向横穿、不同遮挡与速度。首轮用软障碍代理和 0.3–0.5 m/s 自机限速 | 成功 ≥85%、碰撞 ≤2%，对指定交叉场景在制动包络内停/绕，报告动态误判 |
| 5 视觉与估计 | 用深度图生成同一扇区，加入真实回放、黑洞、标定偏差、VIO 漂移与重置 | 相比理想观测成功率下降 ≤10 个百分点，碰撞 ≤2%，无陈旧动作越权，测物料覆盖 |
| 6 硬件域随机化 | 借实测质量/惯量、电压、制动迟滞、时间偏斜、连续掉帧等，地面加安全状态机 | 名义场景成功 ≥90%、碰撞 ≤1%；乱序、传感器和伴飞失联注入全部进入预期安全状态，通过双模拟器与板上回放 |

名义评估要覆盖可成功的任务，压力评估允许任务中止并考察安全退出。第 4 阶段的解析动态观测先用于算法开发，实飞动态功能在第 5–6 阶段校验误差后才启用。

## 7. ARM 运行预算与制动模型

### 7.1 资源预算

以下为并发负载的**规划估算和验收预算**。ARM CPU 以平均单个逻辑核的等效占用描述，A76、A55 与 H618 同百分比的处理吞吐不同。VIO 和匹配的 TideSense 运行数来自上文厂商数据；主机各模块数值以帧大小、每帧处理工作量和保守预留估算。主机和 TideSense 各自记录 RSS/PSS，整机 4 GB 评估只汇总主机实际常驻量，避免重复计共享库。

| ARM 与传感模块 | 输入 → 目标输出 | CPU/加速依据与估算 | 主机常驻预算 | 延迟预算或依据 |
| --- | --- | --- | ---: | --- |
| TideSense 双目获取 | 2×640×400，20 Hz 同步 | SG2002 摄像通路/FSIN，用出厂配置起步 | 主机无原始帧 | 事件最坏相位 50 ms，加读出/时间映射初预算 5 ms |
| TideSense VIO + 视差 | IMU 200 Hz，图像 20 Hz → 同帧 pose/depth 目标 18–20 Hz 有效 | SG2002 A53/TPU；厂商一次均值 45.16 ms，联合有效 13.44 Hz。分支并发共享资源 | 估计器在 TideSense，TideSense RAM 峰值另测 | 联合阶段 60 ms 高速目标，若 P99 达不到则降速 |
| USB 和接收桥 | 深度+位姿 20 Hz | RNDIS、micro-ROS Agent 与 C++ subscriber，0.10–0.35 核估算 | 50–180 MiB | 8 ms |
| 扇区与动态特征 | 320×200，20 Hz → 18–20 Hz，闭合速度可 10–20 Hz | 64k 像素/帧，预计算投影/ROI，合并健康事件，0.08–0.25 核估算 | 12–35 MiB | 同步/特征合计 7 ms |
| 下视测距光流 | MTF-02P 板端采样，接入飞控目标 20–50 Hz，以实际协议为准 | ARM 只读融合状态。可选 IMX219 下视 ROI 320×240/20–30 Hz，LK/FAST+陀螺补偿估 0.20–0.65 核 | 0–5 MiB，软光流 15–50 MiB | C++ 软光流 5–20 ms 估算，异步，不阻塞深度 |
| VIO 接入/飞控 EKF | pose 18–20 Hz、飞控 IMU 高频 → ARM 状态订阅 30–50 Hz | 飞控做 EKF2，ARM 只做外参、重采样和质量校验，0.05–0.15 核 | 8–20 MiB | 与深度并行；需验证状态年龄 P99 ≤80 ms，超时拒收 |
| RL actor 与约束 | 状态/扇区 → actor 20 Hz；约束 50 Hz | 10.7k MAC/次，FP32 单线程。约 0.02–0.10 核，含调度估算 | 内置 MLP 2–10 MiB，ORT 25–100 MiB 预算 | actor P99 ≤2 ms，拼包与保护合计预留 5 ms |
| 飞控通信 | 命令 50 Hz、状态 30–50 Hz | 目标专用 UART，0.02–0.10 核 | 5–15 MiB | 序列化、送达及相位锁定的 5 ms 目标 |
| 可选标志物识别 | 低分辨率 5–10 Hz | AprilTag/ArUco C++，估 0.1–0.4 核。开前先测 | 15–60 MiB | 异步，不计入控制路径 |
| Linux、日志和余量 | 状态/事件轻量记录，图像短时低频采样 | OS、调度、IRQ、写盘估 0.2–0.6 核，超载优先降图像记录 | 300–800 MiB | 按端到端高分位测核验 |

主机基础模式预算总计约 0.5–1.6 等效核、0.4–1.2 GiB（含系统），实测应留最忙工作核的 CPU 时间余量，并跟踪 Agent、内核软中断、I/O 写回和效能核降频后的 P99。主机解码和匹配回退分支，按 320×200、32 候选视差、20 Hz 计算，约 41 M 像素-视差候选/秒；每候选还有窗口累计、置信度和边界处理。CPU StereoBM ROI 初估额外 0.5–1.5 等效核，StereoSGBM 还需代价聚合，不能套用同一预算。若要把完整 VIO 也搬到主机，应独立以 OpenVINS 做 IMU/双目全链对照，先测 15–20 Hz 吞吐、10 分钟长尾和整机温升，再决定是否更换板或降低速率。 [OpenVINS](https://github.com/rpng/open_vins) · [OpenCV 标定与双目接口](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

- **I/O。** 双路 640×400 mono8 @20 Hz 原始约 10.24 MB/s，RGB24 约 30.72 MB/s。联合 320×200、16 位深度 @20 Hz 约 2.56 MB/s，连同协议、其他传感器再加余量。下视 320×240 mono8 @30 Hz 约 2.30 MB/s，YUYV 约 4.61 MB/s。JPEG 吞吐以实测 P50/P99 大小和解码时延为准。连续写满速深度 10 分钟约 1.54 GB，运行日志保留状态、摘要与有界事件前后短录，禁用持续视频或在回放任务中独立验证。MAVLink 链路占用以实际消息长度计算，例 ODOMETRY 245 B ×20/s、速度指令约 65 B ×50/s、状态约 65 B ×50/s，合计约 11.4 kB/s（8N1 约 114 kbps），115200 边界过紧。条件允许用 460800 或 921600 8N1，配线短并测错帧/串口时延。 [MAVLink 消息定义](https://mavlink.io/en/messages/common.html)
- **DRAM。** 标称 4800 MT/s 若验证总线 16-bit，物理峰值 9.6 GB/s；若 32-bit 为 19.2 GB/s。实物位宽目前待确认，持续带宽用大数组 STREAM triad 单核/多核、以及 USB 与推理并行时实跑。USB/摄像流量的轻载字节数不能推导匹配、解码、DDS 序列化时访问缓存和 DRAM 的流量。以 `perf stat`、`pidstat -t`、`/proc/pressure`、内存吞吐试验和频率统计观测。
- **调度与功耗。** 感知、保护、串口分别设活动队列上限，消息过载丢旧；可测证据显示干扰时再绑核或调优优先级。C++17、SPSC 环形缓冲、预分配和预计算投影优先。NEON 优化先针对 rectification/像素归约等热点。策略单线程、姿态/安全线程准时运行，识别、地图和图像记录可以异步降频。按热稳态和满电到余量阈值反复联测，记录备用频点、RSS 峰值、USB reset、供电瞬态、线程 P99/P99.9。板负载功耗估 2.5–6 W，TideSense 暂按 0.8–2.5 W 预留，两项均待测。
- **ROS 2。** 台架沿用 TideSense 联合模式的 micro-ROS Agent 与一个窄 C++ 订阅桥，地面可用 ROS 2 bag/RViz。飞行进程不依赖 ROS 2 或 DDS 运行导航循环，短协议通过共享内存/本地 socket 接收帧和状态。先用桥测复制、DDS 发现、RSS 和时延，再决定是否维护小 UDP 应用协议，从传感器端直接发送 `seq + t_capture + pose + sectors`。仅设深度 QoS best-effort/keep-last 1，整帧聚合，量化 CPU 与时延改善。 [TideSense 联合数据接口](https://github.com/HumpbackLab/tidesense/tree/master/scripts/vio-depth)
- **推理。** 小 MLP 首选无分配 FP32 C++ 权重导出或 ARM64 ONNX Runtime CPU EP（会话预热、intra/inter-op 设 1、测 P99）。CNN 后续可对比 NCNN CPU/NEON、LiteRT/TFLite XNNPACK。必要时才 INT8，需重测长尾精度及动作误差。帧率不能证明 NPU 可用。PowerVR、A733 NPU 与 SG2002 TPU 是不同硬件和驱动栈，只有 TideSense 原厂深度分支使用 TPU 已有公开板测。若目标值超预算，按先卸载下视、再优化传输/ROI、再换板排序。 [ONNX Runtime CPU 构建](https://onnxruntime.ai/docs/build/inferencing.html) · [NCNN](https://github.com/Tencent/ncnn) · [LiteRT CPU/XNNPACK](https://ai.google.dev/edge/litert/performance/xnnpack)

### 7.2 端到端延迟与量测

事件到制动开始的高速 P99 验收初值 **180 ms**，以下是工程分配，串行上限采用预算和，最终以同一链路分位实测。姿态、状态估计与深度部分并行，只取关键路径，单独验证各自年龄。采用 sensor-driven 策略唤醒；若采用无相位同步的固定 20 Hz 轮询，需另加最多 50 ms。安全链可事件触发立即发布，若等下一次 50 Hz 串口周期，需把相位上界 20 ms 纳入预算并重新评估。

| 串行阶段 | 快速通路预算 | 量测时点 |
| --- | ---: | --- |
| 障碍进入视野到下一帧 | 50 ms | 可控障碍事件与帧序号 |
| 曝光/读出、时钟和传感器对齐 | 5 ms | FSIN 或视频 LED 和 capture 时标 |
| TideSense 图像处理与关联状态估计 | 60 ms | 同帧两分支的完成较晚时刻，日志统计跳帧 |
| USB/Agent/接收队列 | 8 ms | 发送→完整接收 |
| 主机状态对齐和扇区计算 | 7 ms | 观测时间戳与打包完成时刻 |
| 策略与安全层 | 5 ms | 原始动作、裁剪动作时标 |
| MAVLink 连续帧输入飞控 | 5 ms | UART TX、飞控收到命令 |
| 速度环和机体建立可测减速 | 40 ms | 飞控 IMU/视频和斜率判定 |
| **预算和** | **180 ms** | 多源时间对齐后，对每次事件计算端到端 |

用闪光/有纹理可控挡板、串口或 GPIO 示波记录、PX4 ulog 和独立视频对时，报告 `capture→policy`、`capture→flight controller`、`hazard→a_effect`、样本年龄、丢帧和超预算次数，在真实安装、负载及电池条件下持续至少 10 分钟。掉一帧时应至少按 230 ms 或运行保护层立即更保守，不能用正常送达的样本覆盖漏检。CPU profiling 在离线回放测一次，在整链打开日志再测一次。

### 7.3 速度、制动与视野

在 2 m/s 时，100 ms 飞行 0.20 m，180 ms 飞行 0.36 m。设 `v` 为朝障碍物速度，`τ` 为最不利实测反应时间（含数据年龄、执行迟滞等），`a>0` 为低电压和飞行方向下依实测选择的可用减速度下界，`M` 为旋翼前缘、测距误差及安全净距合成余量。先假定延迟期间速度被约束不增长。若它能继续加速，改用延迟期间最不利的位移和制动开始速度计算。

```text
D_required_static = M + v*tau + v^2/(2*a)
v_max_static = -a*tau + sqrt((a*tau)^2 + 2*a*(D_effective - M))
D_required_approaching = D_required_static + u*(tau + v/a)
tau_latest_static = (D_effective - M - v^2/(2*a))/v
```

接近障碍项 `u≥0` 是相对导航参考系中障碍物朝我方的速度上界，涵盖反应和制动期间的闭合。对持续向我方前进的物体，制停只覆盖制动时域，还需验证可用让行空间或在先验隔离的动态试验区退出。无速度估计时按场景设更保守的上界，感知无法覆盖时不开放高速。有效探测距离 `D_effective` 要在完整扫掠通道内以目标尺寸、反光、纹理、光照、姿态和遮挡做实测。量测参考点统一用机体中心到障碍物表面。

取工程假设 `a=2 m/s², τ=0.18 s, M=0.35 m`，其中 `M` 初例由 0.10 m 机体半径、0.15 m 深度/姿态/安装误差、0.10 m 残余净距组成，必须替换为真实上界。表为静态直线模型推导值。

| 首次可靠探测 D | 2 m/s 直接到物体的时间 D/v | 留制动余量后的最迟反应 | 静态速度上限 |
| ---: | ---: | ---: | ---: |
| 0.5 m | 0.25 s | 制动距离已不够 | 0.49 m/s |
| 1.0 m | 0.50 s | 制动距离已不够 | 1.29 m/s |
| 1.5 m | 0.75 s | 0.075 s | 1.81 m/s |
| 2.0 m | 1.00 s | 0.325 s | 2.23 m/s |
| 2.5 m | 1.25 s | 0.575 s | 2.59 m/s |

以上取值下，2.0 m/s 静态需 1.71 m，迎面闭合 `u=0.5 m/s` 需 2.30 m；2.2 m/s 静态需 1.96 m，同一迎面模型需 2.60 m。若 `τ=0.23 s, a=1.5 m/s²`，2.2 m/s 静态需 2.47 m，动态约 3.32 m。为试验留额外余量，高速静态档拟要求 **≥2.2 m 有效距离、≤180 ms P99、低电压减速度下界 ≥2 m/s²** 且横纵组合制动同样有效。若任何一项未达，按实测重新限速。动态 2.2 m/s 在现有前视设备上不列为交付项。

对速度方向与机头夹角 `β`、期望前瞻距离 `z`、扫掠半宽 `r_eff`，近似要求共同可见的水平半角 `α_h ≥ |β| + atan(r_eff/z) + α_margin`，沿整个制动轨迹检查；对垂直方向做同样投影并计入俯仰与地面高度。例 `r_eff=0.25 m, z=1 m` 时仅扫掠半宽就占 14°，另加转弯、镜头畸变、机架遮挡、测距参与像素和角度误差。倒车、横向切入、急转和转角近盲区默认减速到能在已观察体积内停止；原地扫视后再前进。净空直线能力单独测 2.2 m/s 速度持续 ≥1 s，以及独立制动余量，不能用于推断障碍飞行的安全限速。

## 8. 硬件整机定量评估与 BOM

### 8.1 动力、供电、续航

T-Motor 8000KV + GF65MMS-2 的 2S 原厂单电机静推曲线，在 8.4 V 左右，35.1 gf 对应约 1.6 A，54.4 gf 对应约 2.8 A，满档栏为 8.3 V、7.4 A、122.1 gf。150 g 悬停需约 37.5 gf/电机，曲线内插约 1.75 A/电机、四路约 7 A，静推约 59 W。若用满档栏四倍粗估，得到 488 gf、约 3.26:1 和 29.6 A，**这些是台架外推上界**。2S 450 mAh 要供 30 A 等于约 67C，接头和内阻对电压和峰流影响大。以将近耗尽的实际负载端电压为准，带防护罩测悬停点、稳定阶跃和安全允许的峰值。目标实测推重比 ≥2.0，重心/混控与竖向余量合格。制动时要同时保高，`a=2 m/s²` 对应理想倾角 `atan(a/g)=11.5°` 和合推力约 `mg/cos(11.5°)=1.021 mg`。实际需要额外抗扰、滚转、偏航和电机饱和余量。电机温度与负载下电流达到部件限值即停止。 [电机原厂图](https://www.t-hobby.com/products/m1103) · [按绕组/桨/电压索引的曲线转录](https://dronemotors.la/motors/t-motor-m1103)

以 2S LiPo 名义 7.4 V、0.45 Ah 得 `E_nom=3.33 Wh`。按为降落与电压降保留 20–30% 的计划，`E_use≈2.33–2.66 Wh`。若整机 45/60/80 W，`t=60 E_use/P` 分别约 3.1–3.5/2.3–2.7/1.7–2.0 分钟。45 W 为较轻载灵敏度示例，150 g 带保护罩可能更靠近 60–80 W。推荐从两分钟以内的任务预算起步，由记录的 Wh、末端安全落地余量和实测平均功率修订。加 2 W 电子负载在 60 W 平台上约缩短 3.2% 的续航，重量导致的推力增加另计。理想旋翼诱导功耗近似随 `m^{3/2}` 增长，150→160 g 约 +10.2% 的诱导功耗，不能直接套用到总功率。电池放电实际记录与标称量分开保存。

板卡电气构型为电池→飞控电源，同时→独立低噪音 5 V 稳压→ARM 和经核验可共用的 TideSense；RC 和 MTF-02P 可用飞控 BEC。设计目标独立 5 V/3 A 连续及余量，评估 2S 放电带载的最小压差，掉压时可选有升降压能力的稳压器。5 V 15 W、85% 效率、输入 6.4 V 时需约 2.76 A，计入电池峰值和线长压降。USB-C 供电角色及 TideSense 的 5 V 来源必须实测，避免两个 5 V 源相互驱动。无桨用可编程负载模拟电流阶跃并测 5 V 最低值，再做带防护静推台架。测 FC/ARM/相机重启、日志掉失、5 V rail 电流和地弹。12 V 轨不用作方案依赖。 [MicoAir 飞控供电限制](https://micoair.com/en/docs/flight-controller/micoair743-aio-series/micoair743v2-aio-35a-manual)

### 8.2 布局、振动与成像

- **空间。** 对称 X 的正方形相邻轴距为 `L=W_diag/√2`。桨间保留 2 mm 的设计裕度时需 `L≥67 mm`、`W_diag≥94.8 mm`，桨平面边长至少 132 mm。用 100 mm 对角距得相邻轴距 70.7 mm、桨尖净距 5.7 mm、边长约 135.7 mm。保护环或电机端配重再增外廓。制作 1:1 CAD/硬纸板，画含电机座孔、桨盘、排线弯曲半径、电池、相机基座及插头的包络图。试装保留维护和拔插空间。若含桨 100 mm，按 2 mm 裕度推得桨径 ≤49 mm，需重新做电机/桨/质量/热预算。
- **重心和散热。** 按 `r_CG=Σ(m_i r_i)/Σm_i`，双目靠近机头时后移电池平衡。比如 20 g 传感器离中心前 35 mm，则 27 g 电池需后移约 26 mm 等效抵消，实际以全组质心核算。初期目标横纵偏差 ≤5 mm，并检查惯量和悬停时四路输出；垂向重心靠近推进平面并保持气流。裸板、插头、束线和减震单独称重。ARM 避开 ESC 热区，实验在带防护罩和实装散热条件下做。桨平衡与飞控 IMU 日志确认振动，TideSense 左右目和 IMU 刚性固定，整体减震后重标外参，避免软垫相对位移和排线遮挡。
- **双目。** `Z=f_x B/d`，误差一阶近似 `σ_Z≈Z² σ_d/(f_x B)`。以示例 `B=0.05 m, f_x=160 px`（320×200 假设，实机从 CameraInfo 读）、`σ_d=0.5 px`，1/2/3 m 的 1σ 误差约 0.063/0.25/0.56 m。D32 搜索下近边界约 `8/31≈0.26 m`，实际再受重叠视角、匹配窗口、遮挡和质量门限限制。小视差 2 m 为约 4 px，独立验证亚像素精度和漏检，尤其 2–3 m。双目安装初值水平对称，俯仰试验 0° 和 5–10°向上补偿前飞机身下俯，选共同视场最大的位置并保持标定。遮挡、墙面、暗区、透明/细杆和单侧纹理少都须记录为未知或降速。 [联合深度分辨率和算法](https://github.com/HumpbackLab/tidesense/tree/master/scripts/vio-depth)
- **下视。** 滚动快门下平移模糊可估 `blur_px≈f_x(v/h)t_exp`，角运动还加约 `f_x |ω| t_exp`，滚动读出形变另算。取 `f_x=160 px,h=0.7 m,v=2 m/s`，仅平移时曝光 2.2 ms 约 1 px，5 ms 约 2.29 px。实际需照明/曝光上限与传感器读出验证、陀螺补偿和 ToF 量纲。地毯、地砖、白地、玻璃和地面水雾需分层，测试不同高度和偏航。
- **联合安装时钟。** 双目与 TideSense IMU 共触发体系，向下模块与独立飞控有各自时钟。下视时钟用采集/积分时标并和飞控对齐，仅融合质量合格样本。AIO 安装方向按手册测到板与机体的实际旋转，完成三轴手摇测试。电池、相机和散热器的最后装配位置应与标定位姿一致。

### 8.3 三种配置

下表为工程预算，格式 **元 / g**。除已注明的厂商规格，质量和零售价区间均为估算。美元网页价格用于估计区间，使用预算换算约 7 元/USD，随渠道与物流变化。裸机记录不等于含线安装重量。账目采用从零采购机上零件口径，包含一块电池、RC 接收机、SD 与轻量稳压相关件。已有件的新增支出另算。 [飞控商店](https://store.micoair.com/product-category/flightcontroller/) · [T-Motor 商店](https://www.tmotorhobby.com/mobile/goods.php?id=1214) · [TideSense $70](https://shop.humpbacklab.com/products/tidesense) · [Orange Pi 售价线索](https://www.cnx-software.com/2026/04/15/orange-pi-zero-3w-an-allwinner-a733-sbc-in-raspberry-pi-zero-form-factor/)

| 机上 BOM | A 保留原件 | B 最小改动，推荐实飞起点 | C 扩展运行范围 |
| --- | --- | --- | --- |
| 飞控 AIO 与四电机 | 430–520 / 10，240–350 / 18.6 | 同 A | 同 A，保留 3S 台架核验 |
| 正反桨 65 mm | 15–30 / 3–5 | 同 A | 同 A，先试原厂 3S 对应曲线 |
| 电池 | 2S 450 mAh，45–85 / 24–31 | 同 A | 3S 650–850 mAh，95–165 / 48–75，选择时减重或靠近 650 档 |
| 伴飞板 | 实物 Zero 3W 4 GB，280–420 / 14–18 | 同 A。需要 IMX219 时才尝试替换为验证过的 Radxa ZERO 3W，需重测 | 先保留 A733。若需直接接 IMX219，采用经 BSP 验证的 Radxa ZERO 3W/专用 CSI 载板方案，采购预留 320–520 / 15–25；取代 A 项计费 |
| 双目 | TideSense，490–650 / 15–28 | 同 A | 同 A；若达不到动态漏检要求，独立前视感知另行定型 |
| 下视及扩展测距 | 首飞不装 IMX219，0 / 0 | MTF-02P 含线，85–160 / 2–5 | MTF-02P、可选 IMX219、左右可选 VL53L1X 模组及固定件，250–500 / 9–18；核验 I²C 地址、交错触发和串扰 |
| RC、机架/护罩 | 35–85 / 3–6，70–145 / 16–29 | 35–85 / 3–6，90–185 / 20–34 | 35–85 / 3–6；120–130 mm 对角轴距承载机架、匹配 65 mm 桨护罩、可转接 25.5 mm AIO，145–260 / 28–45 |
| SD、稳压、线材与附件 | 45–105 / 8–16 | 65–135 / 10–19 | 100–210 / 13–24 |
| **合计** | **1650–2390 / 112–162** | **1775–2620 / 120–175** | **2080–3290 / 159–255** |

| 配置 | 功耗及续航估算 | 功能、修改代价与风险 |
| --- | --- | --- |
| **A** | 电子系统含飞控和 RC 约 4–10 W；典型评估整机用 60–80 W，约 1.7–2.7 分钟 | 保留飞控、电机、桨、电池、板与双目。机架按 100 mm 对角轴距设计，外廓超 100 mm。空场/静态低速闭环。高度依赖可用估计。 |
| **B** | 电子约 4.2–10.3 W，整机评估用 62–85 W，约 1.6–2.6 分钟 | 相对 A 增 8–13 g、125–230 元，两种估算端点同向对照。增加独立高度/光流、稳压余量和支架。约 150 g 与 2000 元在区间内，需用实物称重及采购锁定。保留相机兼容失败的回退路径，静态和净空高速需门槛分别放行。 |
| **C** | 3S 650–850 mAh 名义 7.22–9.44 Wh，70–80% 可用。电子约 5–14 W，整机规划 75–120 W，约 2.5–6.0 分钟 | 相对 B 的估算端点增加约 39–80 g、305–670 元，另有表中感知覆盖增量和电池握持空间。侧视和重定位支持更复杂场景。它放宽 150 g、100 mm 和部分预算约束。3S 峰流、热与探测覆盖均需验证。若前视模块无法可靠覆盖，须继续升级传感器并重做 BOM，不能据 C 规格直接承诺复杂动态高速。 |

C 的侧向测距可用 VL53L1X 载板做低速近场补盲。Pololu 版本裸板 0.5 g，典型 20 mA、典型视场 27°，短模式最大量程约 1.3 m。用各自 XSHUT 配置不同 I²C 地址，测遮挡和串扰。该补盲只覆盖窄角，按数据标记未知区域。 [Pololu 载板及量程条件](https://www.pololu.com/product/3415)

C 中 120–130 mm 是对角轴距，几何无罩外廓约 150–157 mm。若保留同型 M1103 + 65 mm，3S 工况用原厂曲线并实测悬停、电流和热，不能用 3S 手册峰值作为持续额定。如果 C 最终超过规定重量或难以达到动力余量，优先缩减载荷再改动力和机架。B 中若只为下视高度和光流，MTF-02P 的典型增加功耗约 0.2 W，能减少 SBC 相机接入、解码及其峰值 CPU；任意换板的功耗差都要用同一传感栈 A/B 实测。当前资料支持优先保留 SBC。 [MTF-02P 功耗](https://micoair.com/optical_range_sensor_mtf-02p/) · [Radxa CSI 支持](https://docs.radxa.com/en/zero/zero3/accessories/camera)

## 9. Sim2Real 实施

| 平台 | 动力学、视觉与随机化 | 飞控集成、并行与项目用法 |
| --- | --- | --- |
| 解析模型 + Gymnasium / PyBullet | 第一次用实测速度闭环近似（饱和、一阶响应、速度/偏航延迟），再用 PyBullet 质量、惯量、阻力和推进参数；C++/NumPy 提供 FoV 射线和随机化。视觉可用低分辨率渲染及零星图像试验。 | CPU 先完成可测的 2.5D 环境、PPO 与评估。Python 仿真留地面，ARM 只共享观测动作契约。 [PyBullet 无人机环境](https://github.com/learnsyslab/gym-pybullet-drones) |
| Isaac Sim | PhysX、RTX、RGB/深度、IMU、材质与相机标定，适合模拟立体相机，传感器噪声、VIO 退化和滚快形变仍要建模/回放。 | 通用仿真平台。适合有 RTX 时做感知互证，视觉与机器人数量会争 VRAM。飞控联调需桥接。 [系统要求](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) |
| Isaac Lab | 基于 Isaac Sim 的强化学习框架，GPU 批量物理、TiledCamera 和随机化；渲染显著增资源。 | 有训练主机时做扩大规模和 RGB/Depth 对比。先确认与 Isaac Sim、CUDA、驱动的版本矩阵，避免把 NavRL 的旧 Orbit 环境与新版混装。 [安装说明](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) |
| Gazebo Harmonic | 提供关节、旋翼模型、相机/深度、IMU 等。用自建起飞重量、推力和过渡动力学模拟，生成两台带外参相机及带噪状态，Harmonic 中测渲染与控制时钟。 | **主要飞控集成环境。** PX4 `gz_x500_depth` 先跑通接口，再换 150 g 模型、同视场及估计链。ArduPilot 使用相配版插件。少量实例联调，训练吞吐通常较解析环境低。 [PX4 Gazebo](https://docs.px4.io/main/en/sim_gazebo_gz/) · [ArduPilot 插件](https://github.com/ArduPilot/ardupilot_gazebo) |
| Flightmare | 物理与 Unity 渲染解耦，适合快动力学和双目视觉实验，部分真实机器人研究提供复现数据。 | 教学和与论文对照，处理 ROS1/Unity 老版本；飞控协议需另接。 [论文](https://arxiv.org/abs/2009.00563) · [源码](https://github.com/uzh-rpg/flightmare) |
| Microsoft AirSim / Cosys-AirSim | Unreal 支持多相机、深度和丰富场景；相机/IMU 时延和实际特征误差需要额外验证。 | 适合旧项目审查。原 AirSim 仓有历史 PX4 集成，现代依赖与 API 起步成本高。Cosys 是可另外评估的分支。本项目只用它做对照。 [AirSim](https://github.com/microsoft/AirSim) · [Cosys-AirSim](https://github.com/Cosys-Lab/Cosys-AirSim) |

**模型与日志闭环。**

1. 有限测试范围内，先建立解析传感器和速度响应。模拟控制循环每 5–10 ms 积分、策略 50 ms、深度异步约 50 ms。使用速度闭环一阶时间常数初猜 0.12–0.25 s，动作延迟用实测更新。渲染仿真至少应设置外参、视野、帧频、漂移、测量丢失和无法覆盖区域。策略通过与实体相同的输入结构获取状态。
2. 域随机化（Domain Randomization）先设可解释初始覆盖。质量 ±15%、惯量/推力增益 ±20%、偏心 ±5 mm、延迟 50–200 ms 并注入 1–3 连帧掉线、像素噪声、深度偏置随距离平方增长、姿态/外参误差 ±2°、光照与地面纹理多样化。应以量测分布替换上述训练初值，并用额外尾部故障场景评估。先以单因素剥离试验找最敏感参数，再做有关联的随机化，例如低电池电压与较慢制动、低光和两种视觉同时退化。
3. 将日志观测从准确时间和坐标系重放到地面、ARM、SITL。验证 C++ 和 Python 观测、缩放、推理及动作上限相同。先有真值注入的脚手架用于协议测试。正式 SITL 以仿真相机/VIO 或实机回放生成的受扰观测给飞控 EKF，隔离 GNSS、仿真区域真值和评估进程。人工触发丢帧、时钟偏移、RC 中断和估计器复位。
4. **HITL**（Hardware-in-the-Loop，硬件在环）使用实飞飞控、无桨，按 PX4 文档选择受支持的 Gazebo Classic 路线，或用 SIH 运行物理，对外部数传/传感注入逐项确认。Harmonic SITL 与 Classic HITL 有不同接口。若板卡/固件 HITL 不稳定，保留 SITL 加真飞控的 ODOMETRY、串口、供电与 RC 故障台架覆盖，明确无法复现的环节。 [PX4 HITL 与 SIH](https://docs.px4.io/main/en/simulation/hardware)
5. **无桨实物 → 带防护静推 → 受控低速实飞。** 初次只做手飞和接管，验证恒高、位置估计。随后开启 RL 固定高度，先空场、软静态障碍，再低速软质移动障碍，人员位于隔离区域并有独立看护。再独立测净空速度和静态制停，依据第 7 节门槛扩包线。实飞数据只用于系统辨识与离线回放，模型更新后重新跑同一门槛。

## 10. 实装软件架构与接口

```mermaid
flowchart LR
    Cameras["前视 OV9281 双目"] --> Capture["TideSense 采集与硬触发"]
    Imu1["TideSense IMU"] --> Capture
    Capture --> Stereo["TPU 视差与深度"]
    Capture --> Vio["SG2002 SchurVINS"]
    Stereo --> Usb["USB RNDIS / 接收桥"]
    Vio --> Usb
    Usb --> Sectors["ARM 扇区、有效性与短期历史"]
    Usb --> Frames["ARM 外参与时间映射"]
    Frames -->|"MAVLink ODOMETRY"| Est["飞控 EKF2"]
    Flow["下视光流与 ToF"] --> Est
    Imu2["飞控 IMU 与气压计"] --> Est
    Est -->|"融合状态"| Obs["ARM 时间对齐与观测"]
    Sectors --> Obs
    Goal["起飞参考系任务航点"] --> Obs
    Obs --> Actor["PPO Actor，20 Hz"]
    Actor --> Gate["安全约束与监视，50 Hz"]
    Sectors --> Gate
    Est --> Gate
    Gate -->|"受约束速度与偏航率"| Ctrl["PX4 速度、姿态与角速度控制"]
    Est --> Ctrl
    Rc["独立 RC 接管"] --> Ctrl
    Ctrl --> Esc["DShot ESC"]
    Esc --> Motors["四电机"]
    Gate -.-> Log["异步有界日志"]
    Ctrl -.-> Log
```

| 模块与部署 | 数据类型与频率 | 进程/语言与失效处理 | 单独训练 |
| --- | --- | --- | --- |
| 采集与 VIO/深度，TideSense | 原始同步 mono8、IMU；`PoseStamped`、带 `CameraInfo` 的 16UC1 深度 | 原厂 C/C++ 进程，硬件 FSIN。检查序号、跟踪状态、曝光与时间映射；失效时不续发旧位姿 | 标定与调参 |
| 桥与感知，ARM | 20 Hz 帧聚合；`DepthFrame` → `SectorPacket`，每扇区含距、有效标记、可选速度 | micro-ROS Agent/订阅桥独立或窄 UDP，C++；最新完整帧优先，记录丢帧、格式错误 | 几何，无训练 |
| 视觉/状态适配，ARM | `VisionPose` → MAVLink `ODOMETRY`；飞控状态 30–50 Hz → `StateEstimate` | 处理时间转换、协方差、外参、健康、重置计数。有效性不确定时发故障事件 | 无 |
| 状态融合与控制，飞控 | VIO 18–20 Hz 期望，IMU 与控制环用固件原生频率。位置/速度/姿态状态，MAVLink setpoint → DShot | PX4 C++ EKF2 与原生控制，RC 优先。外部连续定位丢失时按已验证模式降级 | 传统标定/调参 |
| 下视，飞控或 ARM | MTF-02P UART 光流/距离，或 IMX219 异步图像 → 光流、质量、积分时间和高度 | 优先 MTF-02P 直连飞控，避免重复融合。路面不适合时置质量差并限制模式 | 无 |
| Mission 与策略，ARM | `Goal` 任务坐标/ID；`Obs` 100 维，`Action` 3 维，20 Hz | C++ 导出 actor，权重与特征 schema 哈希匹配。无效、NaN、错版本或超时进入停/退出状态 | PPO 仅地面 |
| 安全与数传，ARM + 飞控 | 50 Hz 新命令/状态检查；紧急事件可即时发布 | 独立 watchdog 和命令租约，MAVLink 适配器有自己的看门狗，飞控固件失联保护兜底 | 无 |
| 日志与可选语义，ARM | 关键指标随事件，图像环形短录；标签可选 5–10 Hz | C++ 有界队列，低优先级 I/O。写满停止图片记录并报告，不阻塞控制 | AprilTag 无，通用识别另训 |

每个进程间消息携带 `schema_version, seq, capture_mono_ns, arrival_mono_ns, frame_id, validity, reset_count`。姿态用单位四元数、速度和位置 SI 单位、角速度 rad/s。图像帧含步幅、宽高、编码、标定 ID 及采集/完成时戳。进程内使用不可变快照，跨进程定长 POD 或显式序列化。网络源可信链与飞控 RC 控制链各自独立。飞行控制软件只在飞控状态、时钟质量和任务 deadman 一起通过时接受动作。

### 10.1 坐标、时间与标定

- **坐标与变换。** 用 `T_A_B` 表示将 B 中量变换到 A 中。机体系 FLU（前、左、上），策略 `B_h` 是 FLU 的纯航向水平系，飞控为 FRD（前、右、下），ENU 为东、北、上，NED 为北、东、地，光学系为右、下、前。FLU→FRD 用 `diag(1,-1,-1)`。当世界系经验证确属 ENU，ENU→NED 用 `[[0,1,0],[1,0,0],[0,0,-1]]`。室内 TideSense `odom` 是启动建立的局部系，保留可测启动偏航和重力方向，显式求 `T_nav_odom`，固定并验证原点和航向。姿态用旋转矩阵双边变换后再转四元数，`PoseStamped xyzw` 与 MAVLink `wxyz` 顺序不同。TideSense 输出其 IMU/body 的 `T_odom_sensor`，如检测安装变换 `T_sensor_body`，则 `T_nav_body=T_nav_odom*T_odom_sensor*T_sensor_body`。速度需转换坐标系并校正杠杆臂 `ω×r`。飞控内设置位置偏移与应用端补偿二选一且记录。确认发布的协方差也随变换旋转。
- **时钟。** 双目共享 FSIN，TideSense VI PTS 代表到达，曝光中心和姿态估计还有标定偏移。统一到机载 Linux 单调时钟，测 TideSense 到 ARM 的偏移和漂移，做双向 RTT 采样选低时延样本拟合；若利用 ROS 时间映射，应同时记录 boot/system 对应关系并识别系统跳变。与 FC 走 MAVLink TIMESYNC，记录偏移、RTT、重新同步事件。归档采集 `t_capture` 和到达 `t_arrival`，以采集时间对齐姿态、深度与运动，验证机上时间误差 P95 ≤5 ms 的初始目标。超过时标容差时丢旧帧且停止推进。标定过的 offset 只应用一次。 [TideSense 时间戳说明](https://github.com/HumpbackLab/tidesense/blob/master/scripts/schurvins/CAMERA.md) · [MAVLink TIMESYNC](https://mavlink.io/en/services/timesync.html)
- **标定。** 原图模式用标定板重做每目内参、左右外参和 rectification，再用采集的双目/IMU 数据做相机–IMU 外参与时间对齐（Kalibr 或 TideSense 工具）。重投影 RMS ≤0.5 px 为初始门槛，另测多个已知距离的尺度与 P95 深度误差。用夹具和已知轴旋转做 `T_body_sensor` 及下视外参。记录右目 180° 方位和分辨率参数。机架位置、减震安装、镜头焦距或驱动时间戳规则变化后重新验证。 [TideSense 标定](https://github.com/HumpbackLab/tidesense/tree/master/scripts/calibration) · [Kalibr](https://github.com/ethz-asl/kalibr)

### 10.2 PX4 / ArduPilot 的具体接入

**PX4 主线。** 固件与 v1.16 文档对齐后冻结版本。MAVLink `ODOMETRY` 用文档所收的局部参考帧（室内验证 `MAV_FRAME_LOCAL_FRD`），给相对姿态与位置。速度只有在有可验证估计且 frame 一致时才启用相应融合，源数据不足先不融合速度，在 SITL 用 NaN 表示缺省并确认版本处理。用测得的协方差或飞控配置的保守噪声上限，未知协方差采用 MAVLink 定义的未知编码，严禁用零冒充精确。原值、估计器状态和 innovation 一并记入日志。评估 `EKF2_EV_CTRL` 水平位置、偏航、高度、速度融合开关及 `EKF2_EV_DELAY`。若采用 ToF 辅助高度则先测试气压/ToF 高度源配合。PX4 文档通常建议外部视觉消息 30–50 Hz，TideSense 联合模式的 18–20 Hz 是有效实测目标，**低于该建议**。应在目标固件实测融合是否持续、抖动下 innovation、掉帧和故障恢复。必要时扩展 TideSense 的 IMU 预测，输出真实新时间戳的 30–50 Hz 估计及随传播增长的误差，或切换到通过下视融合验证的模式／改变主线。重复旧位姿不能补足频率。 [PX4 外部定位](https://docs.px4.io/v1.16/en/ros/external_position_estimation) · [MAVLink ODOMETRY](https://mavlink.io/en/messages/common.html#ODOMETRY)

设定点走 `SET_POSITION_TARGET_LOCAL_NED`，用 `MAV_FRAME_LOCAL_NED`。把航向系速度旋转进飞控局部 NED（包含任务原点的方向变换），垂向和偏航角速度统一为 NED 约定。设 type mask 忽略位置、加速度和 yaw，使用 VX/VY/VZ 和 yaw_rate（常用组合 1479，冻结版本以字段回显及 SITL 检查为准）。启动先持续发安全设定点超过 1 s，Offboard 需要 >2 Hz 的 proof-of-life，设计 50 Hz 本地发布。飞控 `COM_OF_LOSS_T` 和 `COM_OBL_RC_ACT` 按 RC 与室内可用高度估计确定并实测。不在失定位后尝试自动返回未知航路。对 +X、+Y、+Z、正偏航各做一轴仿真和无桨验证。 [PX4 Offboard 与支持的设定点](https://docs.px4.io/v1.16/en/flight_modes/offboard)

**ArduPilot 后备。** 用 Copter 目标 `MicoAir743v2`，按 ExternalNav 设置 EKF3 源、原点与参数。文档要求外部定位 4 Hz 以上，选 `ODOMETRY` 并从现场测摄像位置的融合质量。同样使用有局部定位能力的 Guided 与 `SET_POSITION_TARGET_LOCAL_NED` 速度三轴，构造速度+偏航率掩码后，在 SITL 实测实际固件处理；Guided_NoGPS 的姿态接口无法代替该速度闭环。测试 Guided 超时及 RC failsafe，串口协议匹配。切换固件需重新完成全套估计器、动作方向、延迟和硬件台架测试。 [ExternalNav 与消息频率](https://ardupilot.org/dev/docs/mavlink-nongps-position-estimation.html) · [Guided 接口](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html)

### 10.3 目录、配置与测试入口

以下是后续实现目录及命令契约。本文交付方案文档，示例中的项目入口是拟新增的文件。

```text
airplan_RL/
  docs/rl_drone_navigation_feasibility.md
  configs/
    airframes/micro150.yaml
    sensors/tidesense_joint.yaml
    training/ppo_mvp.yaml
    safety/indoor_mvp.yaml
    firmware/px4_1_16.params
  common/
    schemas/                  # 观测、动作、标定版本和消息契约
    calibration/              # 相机、IMU、时间、安装标定
  sim/
    envs/                     # 解析与 PyBullet 环境、真值隔离
    gazebo/                   # 150 g 模型与任务世界
  training/
    train.py
    evaluate.py
    export_actor.py
  onboard/
    CMakeLists.txt
    sensor_bridge/
    estimation_adapter/
    nav/
    safety/
    mavlink_io/
    replay/
  tests/
    unit/
    replay/
    integration/
  artifacts/
    manifests/                # 数据、权重、版本、散列和标定来源
```

地面准备独立 Python 环境。先用已审查的 PyBullet 示例做上游冒烟，再实现本项目的固定频率环境与测试。第一次运行记录项目仓库/SITL/传感器各 SHA、依赖解析结果、OS/架构、权重 SHA256、地图/评估种子、运行配置。每次实飞的 ulog、机载 trace、真值和校准绑定同一个 run ID。训练/测试地图不交叉。导出时将 1,000 组观测（含边界值和无效掩码）作为 golden vectors，验证 Python 与目标 ARM 动作误差最大值 ≤1e-4。若同运行时为 FP32，先修预处理或矩阵方向，再允许模型替换。

```bash
git clone https://github.com/learnsyslab/gym-pybullet-drones.git
cd gym-pybullet-drones
git checkout 781e4340fd1a83d643ae8f874b9ec0172d0a99d3
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m gym_pybullet_drones.examples.learn --help
```

确认依赖安装成功后可用上游 `--gui false --record_video false` 做 CPU 无图形冒烟。项目入口实现后，建议统一 `python -m training.train --config configs/training/ppo_mvp.yaml --seed 17`、`python -m training.evaluate --manifest <run.json> --suite heldout_static`、`python -m training.export_actor --manifest <run.json> --format onnx`，同时把导出输入的方法放在 `common`。对比试验同步归档不同算法相同样本预算、相同 CPU/GPU 时间预算两种结果。

## 11. 安全机制、试验与回退

| 触发与风险 | 动作及恢复 | 注入验收 |
| --- | --- | --- |
| RC 介入或接管开关 | 操作员经独立 RX 切换飞控模式，飞控获得最高优先级。ARM 释放 Offboard，重进需人工允许 | 无桨和隔离飞行区多次切换，包含 ARM 启动中、崩溃和 USB 断线 |
| RC 失联、UART/进程超时 | 飞控本身配置 RC failsafe。MAVLink bridge 对 actor 用租约，P0 初值约 100 ms，逾期有状态可先零速度，若持续失败交给已验证的 Land/Altitude 手动模式或飞控失联动作。监视外部 setpoint 是否停止，不能持续重发陈旧命令 | 断电、停止进程、拔串口和 RC loss 各测至少 10 次，检查模式、期限与机动剩余距离 |
| 视觉陈旧、未知或 FoV 外运动 | P0 初始阈值深度年龄 120 ms、姿态年龄 80 ms，或当前速度推导的更小值。若仍有可靠位置，可短暂停和原地扫视。画面重新有效连续 ≥0.5 s 才考虑恢复；多次失败结束任务 | 局部遮挡、低纹理、强反射、乱序、50–250 ms 延迟和丢帧注入。每个故障检查推进禁用 |
| 定位丢失、重定位跳变 | 没有横向位置时不能基于陈旧位姿保持。若下视和高度有效，可执行经验证的低风险垂直下降或退到人工模式。悬停只在仍有合格状态估计时用。触发锁存，重新定位后人工重新授权 | 速度/位置/高度故障分别测试，确认飞控模式自身可用，验证正负 yaw 与 reset 计数 |
| 动作异常、偏航角过大、加速度/jerk 超限 | 约束输出范数、控制变化率、试验高度和可见性。正常平滑滤波不能拖延紧急制动。安全层基于测得实际速度做保护，限制下一动作允许范围，无合法运动时清零/移交 | 回放 NaN、模型输出越界、连续推力饱和，验证 watchdog 优先级 |
| 高度越界、低电量与过温 | MVP 期望高度约 0.8 m，导航区初始 0.6–1.2 m。接近地面且高度有效时禁止继续向下，降落状态机接管。由飞控电池阈值及放电曲线触发返停或原地安全降落。CPU 温升、压降或重复重启时暂停试验 | 低电压注入、遮挡下视、测距错值与拟定落地区条件；滚动日志记录主机电压、温度和复位 |
| 碰撞风险、试验边界或持续动态接近 | 首先制动并阻止进入未知可见性；有合法横向可通行方向时由策略绕开，若同时失效按状态机移交。仅用无人员隔离试验区、软障碍与清空的人工接管通道 | 对静障和软质移动体预定义可用走廊与撤退条件，测独立距离与停车轨迹 |

状态机可从 `MANUAL→READY→ACTIVE→BRAKE/HOLD→LAND/MANUAL`。视觉恢复且稳态可在未失定位的 `HOLD` 重进，定位 reset、接管、欠压、失联等锁存到人工允许。飞控优先级高于伴飞。确定性保护先对预计速度扫掠体和上限做一维/分方向约束，必要时再研究控制屏障函数（Control Barrier Function，CBF）或可达性验证。训练中使用同样覆盖规则和超时。高速模式每次发命令前按当前观测年龄与配置的延迟上界重算可制停速度。P99 用于验收，单次超限触发降速、制动或移交。发生任何未预期推进或恢复，应中止当前档位、保存日志并重跑回退档。切桨类紧急动作只在明确的地面试验和经验证的人机操作流程中使用，不能依赖它替代空中制动和保护。

## 12. MVP 和依赖顺序

| 阶段/优先级 | 目标及前置 | 最小实现与验证 | 量化验收及下一阶段条件 | 失败回退 |
| --- | --- | --- | --- | --- |
| 0，P0，与阶段 1 并行 | 识别物料、几何与协议；有实物即可 | 板卡丝印、CAD 或纸样、称重。搭建 TideSense→PC 采集，隔离电源与 UART 并完成静态观测 | 核实主要 SKU；可装性、5 V 稳压方案、USB 连续读写、云端无依赖。尚无硬件时先做阶段 1 | 暂停采购更多视觉件；用方案 A/静态日志圈定瓶颈 |
| 1，P0，可无硬件 | 最小空场导航 | 2.5D Gymnasium，固定高度和单 actor，PPO/指向目标对比。测三随机种子 | 空场成功 ≥95%，误差 P95 ≤0.30 m，观测/速度坐标单测全部通过，才加静障 | 先用固定速度和微分响应找动作、增益和奖励错位 |
| 2，P0 | 同一闭环学习静态局部绕障，依赖 1 | 前视射线压缩、未知掩码、保护层、训练/评估种子隔离 | 第 6 节 Stage 2 门槛，优于仅停基线，干预率 <15% 的初始目标，才加飞控与传感器 | 降密度、加短时记忆、重调奖励，保留空场模型 |
| 3，P0 | 建立真实感知和推理回放、PX4 SITL，依赖 0–2 的接口 | 从厂商联合脚本收日志，同步定位和深度，运行 C++ 观测/策略；SITL 用同一接口 | 10 分钟并发无重启，观测动作一致误差 ≤1e-4，actor ≤2 ms P99。P0 联合有效配对目标 ≥15 Hz，记录深度覆盖、pose/深度年龄，同时验证 EKF 和保护，才进入硬件台架 | 独立 VIO + 空场，或改善纹理/降分辨率/分支卸载。仍无位姿时不上自主档 |
| 4，P0 | 无桨集成并实测推进，依赖 3 | 无桨联调、RC、串口阶跃、欠压和看门狗。防护台架测多电机等效负载、重心、质量和热 | 低电压下实测推重比 ≥2、5 V 母线稳定，RC 及故障注入预期转移 100%，日志完整，才首飞 | 改 BEC/接线，减重或提高供电余量，回退模拟 |
| 5，P0 | 受控 0.3–0.5 m/s 空场与静障实飞 | 手飞悬停/接管开始，依次空场和软障碍。监视估计创新及传感器年龄 | 各类至少 20 趟，目标成功 ≥90%、碰撞 0、非计划模式跳变 0、独立量测紧急净距阈值内有效退出；记录最小净距 P5。静障连续通过才提速 | 立即回退空场 + 人工控制，检查误差源并重跑阶段 3–4 |
| 6，P1 | 扩到狭门、低速动态及 2.2 m/s 净空静态两个独立方向 | 按课程 3–6 增难，先记录测距/时钟及制动。净空先测速度跟踪；满足距离、时延、制动门槛再静障高速 | 静态高速低电量方向覆盖实测 `D≥2.2 m`、P99 ≤180 ms、`a≥2 m/s²`。每种拟放行障碍和光照做至少 50 次边缘/正面/姿态组合复测，记录漏检及延迟分布。任何关键扫掠区域漏检均收紧操作域或降档。至少 50 趟定型前测试；低速动态另验避让、遮挡及停止 | 取消高速场景，按第 7 节降限。动态回到 0.3–0.5 m/s |
| 7，P2 | 长时、重复定位、语义和分层，依赖 6 的低速覆盖 | 可达图、高层 RL 选子目标和重定位；比较 B 与 C | 同一分布下长任务成功改善、有持续定位、故障时安全状态可验证，才扩大运行区域 | 保留 B 和短程相对目标，缩小地图范围 |

阶段 1 的最小客观实验从今天开始可在普通地面计算机上完成，固定一个小工作区和空场/单柱场景，训练 3 种子，在留出位置/航向上和“指向目标＋同保护层”对比。同步拿可到手的 TideSense 记录 10 分钟联合日志。前者区分策略能否改变路线，后者区分实机观测是否够用。实飞低样本零碰撞只标识已观测结果，例如 20 趟零事故的一侧 95% 上界约 14%，不能据此声称低事故率。要提升证据，用更多测试、场景分层、确定性边界验证和完整故障注入。

## 13. 未决项与必须实测清单

| 项目 | 方法和数据 | 决策依据 |
| --- | --- | --- |
| 含桨尺寸、各件重量与重心 | 实机逐件称重、CAD/纸样、电池带线和护罩、插头弯曲后的外廓，实际称重重心 | 锁定机架尺寸定义，A/B 含桨 100 mm 需求时重新选型 |
| 电池、推力、控制能力 | 静推四路、低电压阶跃、负载电流、RPM、支路 5 V、实飞制动轨迹和 ulog | 至少留 ≥2:1 推重和受控姿态余量，再定高速限速 |
| Orange Pi 型号与相机 | 丝印、设备树、DRAM 颗粒、CSI pinout 和驱动，板实物插接和并发稳定抓帧 | 优先保留板；失败时用独立下视。待到确有下视原图需求再换兼容板 |
| TideSense VIO 和深度 | 静态黑白墙、过曝、运动靶、薄杆、斜面和振动；量测 0.25–3 m；记录有效率/盲区和偏差 P95 | 重点确认 2.2 m 探测有效性与可见扫掠体。至少分材质/光照统计漏检，过不了就收紧速度与操作域 |
| 轨迹估计和时钟 | 标定尺或外部只读真值测 5–10 m 回路、姿态轴、重启、偏移及 99 分位输入年龄 | 初期 5 m 闭环漂移 ≤0.15 m 或任务容差的约一半；精度或步时不达标加光流、锚点或缩短路径 |
| Linux 板上长尾 | 源时间与 GPIO、USB、串口和 IMU 同时记录，打开全部生产模块、测热稳态与低电压 | 基础链 P0/高速分别验收，不能从 4 GB 推导达标 |
| 下视与高度恢复 | 0.6–1.2 m、不同材质/曝光，在静态和运动时记录 ToF、光流有效率、漂移及落地条件 | 高度与横向不可用时，必须有已评估的 RC 接管/降落模式 |
| 真实航线安全 | 软障碍和低速任务逐级验证，并注入功率、定位与视觉故障 | 只有配置、模型、运行场景和回退动作全部入档的档位才能放行 |

## 14. 五个问题的明确结论

**Q1。** 可做相对航点、可控室内环境下的低速静态绕障。约 150 g、2000 元有可能落入 A/B 的物料区间，需称实物并锁定价格。100 mm 若为对角轴距可以布局验证，若为含桨外廓则要换桨和动力结构。全功能、复杂动态避障以及原始三项限制同时满足的证据不足。

**Q2。** 在真实 A733 4 GB 上，TideSense 卸载 VIO 与深度、ARM 扇区和小 MLP、下视由飞控直连时，基础链具备合理的 CPU/RAM 预算。全并发必须实测，首要瓶颈是 TideSense 有效位姿/深度、视场和时延尾部，其次是低压制动、功耗及 USB/调度。IMX219 直连仍待确认。净空 >2 m/s 可独立验证，验证过的静态绕障可按 2.2 m、180 ms 和 2 m/s² 的门槛开启。复杂动态 >2 m/s 缺少覆盖证据。若实物是 H618，需另测主机上的解码/匹配能力，继续优先卸载。

**Q3。** 选 B，加独立安全层。以 20 Hz 的 100 维观测和 PPO MLP 控制水平速度、横移与航向，飞控保高并稳定。B 把策略从相机、姿态和电机反应的具体实现中解耦，易将估计器误差、真实帧率和时延纳入训练。出现 U 形、跨房间导航需求后，再将高层 RL 子目标和拓扑记忆加入 C。

**Q4。** 选 gym-pybullet-drones 的环境、速度接口和 PPO 示例，NavRL 的动态/静态特征、策略接口与评估，以及 TianAn2411 的 SITL 训练和动作适配。重做尺寸、系统辨识、深度观测、时钟/坐标、估计器对接及安全闭环。三者分别服务于物理仿真、策略设计和飞控回归，均需版本及许可锁定。

**Q5。** 两条工作线立即开展。软件线上实现固定高度、估计态和速度闭环，先空场再单柱对比相同保护的目标直飞策略，用留出场景的成功率、碰撞率、干预率和路径长度判定导航价值。硬件线上核定板卡、称重和画桨盘，采 TideSense 的 10 分钟配对/时延/质量日志，再做供电与动力台架。空场 ≥95%、静障 ≥90% 且碰撞 ≤2% 的仿真门槛，以及连续可靠融合、命令超时可回退，是进入无桨和低速实飞的条件。

## 15. 参考资料索引

- 硬件原始资料和访问日期见第 3、8 节。首读 [TideSense 证据与限制](https://github.com/HumpbackLab/tidesense/blob/16a064dc65df9bd06bd8b9948cd540bff3ecd5fd/scripts/vio-depth/VALIDATION.md) · [MicoAir 原厂飞控手册](https://micoair.com/en/docs/flight-controller/micoair743-aio-series/micoair743v2-aio-35a-manual) · [M1103 原厂测试图](https://www.t-hobby.com/products/m1103)。
- 实飞的导航研究以 [NavRL](https://arxiv.org/abs/2409.15634) · [Vision-Guided Outdoor Flight and Obstacle Evasion](https://arxiv.org/abs/2605.24449) · [CaMeRL](https://arxiv.org/abs/2605.14810) · [Learning High-Speed Flight in the Wild](https://doi.org/10.1126/SCIROBOTICS.ABG5810) 为主。Agile Autonomy 用于模仿学习对照。
- 算法和工程接口见第 6、9、10 节。飞控落地先读 [PX4 外部定位](https://docs.px4.io/v1.16/en/ros/external_position_estimation) · [PX4 Offboard](https://docs.px4.io/v1.16/en/flight_modes/offboard) · [ArduPilot ExternalNav](https://ardupilot.org/dev/docs/mavlink-nongps-position-estimation.html)。
- GitHub 许可、审查提交和源文件在第 4 节逐项给出。研究使用固定快照，复现环境需另记录子模块与依赖 SHA。
