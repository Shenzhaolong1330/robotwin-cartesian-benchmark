<h1 align="center">RoboTwin 笛卡尔空间基准</h1>

<p align="center"><strong>面向跨本体训练的双臂笛卡尔示范采集</strong></p>

<p align="center">
  <a href="README.md">English</a> · <a href="#一分钟读取数据">快速开始</a> · <a href="examples/data">示例数据</a> · <a href="#真机数采">真机数采</a>
</p>

我们构建这个基准，是为了研究不同机器人本体的构型和动力学响应如何影响策略学习。它在 RoboTwin 中使用策略部署时的末端控制器采集双臂示范。用已有专家轨迹做参考，在新场景里回放验收采集到的命令，再比较不同机器人收到相同动作后的响应。

## 示范预览

| 双 UR5 按铃 | 双 Franka 把罐子搬到锅旁 |
|:---:|:---:|
| ![双 UR5 从三个视角记录按铃动作](docs/media/dual-ur5-bell.gif) | ![双 Franka 从三个视角记录搬罐动作](docs/media/dual-franka-can.gif) |
| 34 个控制步，标称 25 Hz | 148 个控制步，标称 30 Hz |

动图取自实际采集的笛卡尔示范。两条轨迹都另外在相同种子的新场景里回放了实际执行命令，并再次完成任务。[查看两条示范及验收记录](examples/data)

## 真机数采

> [!NOTE]
> 仿真采集和我们的真机遥操作沿用同一套数据逻辑。把发令前的观测和末端动作请求对齐，再从后续观测里记录机器人怎样响应。RoboTwin 中的参考轨迹由脚本专家提供。 [双臂真机遥操作 · X-embodiment](https://github.com/Shenzhaolong1330/dual_arm_teleop/tree/X-embodiment)

## 从「刚才走了多少」到「下一拍该发什么」

沿夹爪下压的方向放一把尺子，刻度越大，夹爪离铃面越近。假设官方专家回放关节轨迹时，依次录下了 **90 → 100 → 110 → 120 mm**。现在换成我们要部署的末端伺服器，再沿这些位置按一次铃。下面的数字是示意，命令原样送入伺服器。

1. **走到哪儿，要等这一拍结束才知道。** 夹爪从 90 mm 出发，收到 +10 mm 的请求。按铃配置每拍约有 40 ms 仿真时间，关节驱动需要在这段时间里追上目标。假如下一次读数时只走了 6 mm，夹爪就在 **96 mm**，离专家的 100 mm 还差 4 mm。
2. **照搬专家每拍走的距离，落后可能越来越多。** 专家下一拍从 100 mm 到 110 mm。如果照搬 +10 mm，我们从 96 mm 出发，只会瞄准 **106 mm**。走满 10 mm，还是差 4 mm。如果这一拍也只走了 6 mm，读数就是 102 mm，差距增到 **8 mm**。
3. **每一拍都重新量位置，再决定发什么。** 采集器看到夹爪在 96 mm、专家下一点是 110 mm，于是发出并记录 **+14 mm 的请求**。假如下一帧读到 104 mm，**实际走的是 104 − 96 = 8 mm**。再下一拍，专家到 120 mm，采集器就从 104 mm 请求 +16 mm，把新的一段 10 mm 和前一拍还差的 6 mm 一起算进去。

### 采集时的控制框图

```mermaid
flowchart TD
    R["专家下一帧的绝对末端位姿"] --> E["以当前实测末端位姿计算增量"]
    E -->|"action · 请求增量"| C["命令处理：缩放、延迟、平滑"]
    C -->|"executed_action · 伺服输入"| S["定步长伺服：限幅、局部 IK"]
    S -->|"关节驱动目标"| P["RoboTwin 物理仿真：关节驱动与物体接触"]
    P --> O["下一拍观测：三路 RGB、实测末端位姿"]
    O -.->|"反馈到下一条命令"| E

    classDef reference fill:#e8f2ff,stroke:#4a79ba,color:#142c4a
    classDef control fill:#fff2dd,stroke:#a56523,color:#422706
    classDef feedback fill:#e5f6ef,stroke:#42816a,color:#153d32
    class R,E reference
    class C,S control
    class P,O feedback
```

采集时，每行 HDF5 保存发指令前的观测、模型要学的请求动作 `action`，以及处理后送进伺服器的 `observations/executed_action`。机器人实际走了多少，可以从前后两个观测读出来。训练时模型学习根据观测发出请求。验收时，采集器用同一机器人、控制配置和种子重建场景，直接重发保存的伺服输入。任务再次成功，示范才收录。 [数据与回放细节](docs/data.md)

## 与原版 RoboTwin 的区别

| 控制路径 | 训练动作来自哪里 | 执行时怎么走 |
|---|---|---|
| **原版关节控制（`qpos`）** | 取专家示范中下一帧记录的**关节驱动目标角度**。 | 给关节轨迹分配时间后，再在指定本体上执行。 |
| **原版绝对末端控制（`ee`）** | 取专家示范中下一帧末端**实际到达的位姿**，作为绝对目标。 | 每个目标重新规划关节轨迹，一条命令占用的仿真时间由规划出来的轨迹决定。 |
| **本仓库的末端增量伺服（`ee_delta_servo`）** | 在重新采集时，从**这一次的实测位姿**到专家下一参考点算出新的请求。 | 在设定的物理子步预算内追踪目标，记录伺服输入，并重建场景验收回放。 |

原版采集用缓存的专家关节路径验收示范，同一次录制可以导出关节和末端标签。本仓库把录下的末端位姿作为路标，再用部署时同一套 Cartesian 伺服重采一遍。 [原版采集](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/scripts/collect_data.py#L268-L294) · [原版标签导出](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/utils/pkl2hdf5.py#L147-L171)

## 哪些实验适合用这个仓库

- **用多个本体的示范训练同一个策略。** 每只手都用世界坐标系下的三维平移增量、三维旋转向量和一个绝对夹爪目标。双臂共 14 维，UR5 和 Franka 即使关节布局不同，也能共用一套动作格式。 [动作约定](docs/policy.md)
- **为部署时的控制器重采数据。** 如果原始示范记录的是专家到过的位置，而上线的策略要按固定周期输出增量，可以把原始位姿作为参考，用部署时的伺服器重跑，采集它实际收到的命令和对应观测，再逐条验收回放。
- **做控制器对照。** 固定场景和动作序列，只改变控制频率、命令延迟或平滑，比较机器人下一拍怎么走。即使两台机器人收到同样的「向下走 10 mm」，驱动、惯量和物体接触也会让结果不同。命令前后的观测保留了这些差异，因此数据里隐含着各本体在当前控制配置下的动力学响应。 [控制与场景配置](docs/variations.md)

随包示范验证了双 UR5 和双 Franka 上的采集与任务级回放。跨本体联合训练的收益和迁移效果需要用训练后的策略评估。

## 一分钟读取数据

在仓库根目录使用 Python 3.10 或更高版本。读取样本只需 CPU。

```bash
python -m pip install -e .
python -m robotwin_benchmark.dataset examples/data/dual-ur5-click-bell/episode.hdf5
```

输出会显示 34 帧及执行命令字段。训练代码可以直接取一个时刻的观测和接下来 16 个动作：

```python
from robotwin_benchmark.dataset import training_sample

sample = training_sample("examples/data/dual-ur5-click-bell/episode.hdf5", index=0, horizon=16)
print(sample["state"].shape, sample["action"].shape)  # (14,), (16, 14)
print(sample["action_mask"].sum())                   # 16；接近回合末尾时有效步数会减少
```

## 在自己的 RoboTwin 上重放

进入已有的 Linux RoboTwin 2 环境，确认 SAPIEN 能渲染相机、MPlib 和 cuRobo 能做规划，并装好任务资产。以下命令假设 RoboTwin 和本仓库是同级目录。准备脚本会生成独立运行目录，并链接已有资产。

```bash
python -m pip install --no-build-isolation --no-deps -e .
export RW_SOURCE=../RoboTwin
export RW=../RoboTwin-cartesian
python scripts/prepare_target.py --source "$RW_SOURCE" --output "$RW"
python -m robotwin_benchmark.replay --robotwin-root "$RW" \
  --episode examples/data/dual-ur5-click-bell/episode.hdf5
```

## 采集数据，接入模型

用下面的命令重新采集按铃示范。回合目录中的 `receipt.json` 记录专家规划、专家轨迹复现、笛卡尔纠正、独立回放四个阶段。通过验收的目录里会有 `episode.hdf5`。

```bash
robotwin-collect --robotwin-root "$RW" --task click_bell \
  --config examples/data/dual-ur5-click-bell/input_config.yml \
  --instruction "Click the top of the bell with the robot gripper." \
  --seed 800370000 --output runs/bell-demo
```

接模型时，先在冻结场景中测试一个 10 步回合。示例策略每步让左臂沿世界系 x 轴移动 1 mm。将 `--policy` 替换为自己的 Python 文件及工厂函数即可接入模型。默认一次预测 16 个动作，执行前 8 步再读取观测。

```bash
robotwin-bench run --robotwin-root "$RW" --panel pair900 --cell 0 --slot 0 \
  --policy examples/cartesian_policy.py:create --max-steps 10 --output runs/policy-check.json
```

## 去哪里改

| 用途 | 入口 |
|---|---|
| 改模型的输入和动作输出 | [示例策略](examples/cartesian_policy.py)、[状态、旋转和夹爪约定](docs/policy.md) |
| 加相机位姿、视场角、控制延迟或平滑条件 | [配置目录](configs)、[如何读回实际参数](docs/variations.md) |
| 批量采集或跑冻结评测 | [批量采集](scripts/collect_seeds.py)、[逐场景评测](scripts/run_panel.py)、[面板说明](docs/variations.md) |
| 将接口接入另一份 RoboTwin | [移植说明](docs/setup.md)、[伺服与相机集成](integrations) |
| 验证代码及演示数据 | 安装 `python -m pip install -e '.[images,transport,test]'`，运行 `python -m pytest -q`。 |

新增代码采用 [MIT](LICENSE)，两条随包示范及预览采用 [CC BY 4.0](examples/data/LICENSE.md)。[第三方署名与许可](NOTICE.md)
