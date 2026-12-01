# RoboTwin 笛卡尔空间基准

在 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) 里用同一套双臂末端接口采集示范、接入模型和回放动作。模型看头部与双腕三路 RGB、任务指令和双臂状态，输出世界坐标系下的位姿增量及夹爪开度。换相机、换控制频率或增加延迟，都通过 YAML 设置。

[English](README.md) · [模型接口](docs/policy.md) · [数据与回放](docs/data.md) · [环境配置](docs/variations.md)

| 双 UR5 按铃 | 双 Franka 把罐子搬到锅旁 |
|:---:|:---:|
| ![双 UR5 从三个视角记录按铃动作](docs/media/dual-ur5-bell.gif) | ![双 Franka 从三个视角记录搬罐动作](docs/media/dual-franka-can.gif) |
| 34 个控制步，标称 25 Hz | 148 个控制步，标称 30 Hz |

动图取自实际采集的笛卡尔示范。两条轨迹都另外在相同种子的新场景里回放了实际执行命令，并再次完成任务。[查看两条示范及验收记录](examples/data)

## 设计理念：用回放检验动作数据

**遥操作数据要能教会策略，在这具本体上发出什么动作，会产生怎样的运动和接触。** 以按铃为例，操作者请求末端向下移动 1 厘米。即使两台机器人收到相同请求，控制延迟、关节刚度和接触响应也可能不同。在下一帧里，一台的夹爪可能已经压下铃面，另一台还在接近。动作生成需要学到的，正是当前观测、动作输入和后续观测之间这种随本体而变化的关系。

本基准用仿真专家提供动作请求，把这条遥操作数据原则落实到每个控制步：同步记录动作前的三路图像和末端实测状态、请求动作（`action`），以及经过延迟、平滑等处理后实际下发的命令（`observations/executed_action`）。后续图像和末端实测状态反映机器人对命令的响应。这样可以区分操作者想让机器人怎么动、控制器收到了什么，以及机器人实际怎样动。

**进入动作生成训练集的验收标准是独立回放成功。** 采集器使用原本体、控制配置和场景种子重新创建场景，按原顺序下发保存的执行命令。按铃示范只有在回放中再次触发按铃成功判据，才进入训练集。若回放失败，画面仍可用于理解任务，但这组动作标签能否在该本体上产生所示结果尚未得到验证，因此排除在动作监督之外。[数据与回放细节](docs/data.md)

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
