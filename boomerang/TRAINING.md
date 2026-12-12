# 训练与打包

在 Linux 或 WSL 的 `boomerang/` 目录执行以下示例。训练需要支持 OpenMP 的 g++、Python 3.10 以上版本、NumPy、PyTorch 和支持 BF16 的 CUDA GPU。直接测试现役 [player.cpp](player.cpp) 只需 Python 标准库、g++ 和开发包。

## 自我对弈

```bash
python3 fetch.py --official
mkdir -p build
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared -Ikit env.cpp -o env.so
python3 train.py --threads 12 --games 1024 --seed 341 --iters 1300 --save 100
python3 pack.py check/policy001300.npz -o build/base.cpp --encoded build/base.b85
```

`env.cpp` 并行运行裁判，`train.py` 用 PPO 更新策略和价值网络。每轮默认同时运行 1,024 局，每局取 64 步、两个座位，共 131,072 次动作决策。初期部分训练局从较近的随机位置开始，最终评测使用官方初始条件。

默认两个座位都使用当前策略。加 `--variety 1` 后，每四个环境中三个给一个座位加入随机走位、出手和预判偏好。PPO 更新仅取其余座位采样的动作。`--resume check/last.pt` 可以恢复训练，`--iters` 是目标总轮数。只加载自己可信的检查点。保留模型前可在输出目录创建空文件 `halt`，当前轮训练结束时保存并退出。续训前应移走这个文件。

## 用本地对局训练方向预测

```bash
python3 evaluate.py build/base.cpp o1 o2 strong --rounds 20 --tag practice --replays --workers 3
python3 traces.py build/practice-o1 build/practice-o2 build/practice-strong --out build/practice.gz
g++ -std=c++17 -march=native -O3 -Ikit samples.cpp -o build/samples
gzip -dc build/practice.gz | build/samples build/train.bin 1 both build/val.bin
python3 train_trace.py --data build/train.bin --validation build/val.bin --out build/trace.npz --epochs 55
python3 pack.py check/policy001300.npz --trace build/trace.npz \
  --params 0 0 0 6 1 .60 .14 -o build/candidate.cpp
python3 kit/play.py --source build/candidate.cpp --preflight
```

`traces.py` 只从指定的本地回放提取地图、种子、座位和动作。`samples.cpp` 在官方引擎中重演这些动作。输入使用当步的 `Game::observe`，未来几步的实际位置用于生成训练标签。每个方向的分数按最近接近距离和到达时间计算。实际对局里对手会变招，分数不能解释成精确命中概率。

`samples` 的参数依次为输出文件、采样间隔、是否取双方样本和可选的验证文件。示例将种子能被 13 整除的对局划给验证集。训练和验证分组是后续实验加入的功能。第 2 版训练时使用了多个旧版本与官方对手的 3,360 局练习，打乱整局后按样本顺序留出末尾约 8%。这两套数据划分不同，模型也会随计算环境和采样顺序变化。复核参赛结果时请直接用仓库提供的 `player.cpp`。

## 可选的风险预测实验

```bash
python3 generate.py build/base.b85 --games 12000 --workers 5 --output build/self.gz
g++ -std=c++17 -march=native -O3 -Ikit -DDEFENSE samples.cpp -o build/defense
gzip -dc build/practice.gz build/self.gz | build/defense build/rtrain.bin 1 both build/rval.bin
python3 train_trace.py --risk --data build/rtrain.bin --validation build/rval.bin \
  --out build/risk.npz --epochs 40
python3 pack.py check/policy001300.npz --trace build/trace.npz --risk build/risk.npz \
  --bits 6 --params 0 0 0 0 1 .60 .14 0 20 12 8 -o build/experiment.cpp
```

`generate.py` 用本仓库的 `player.cpp` 作为运行框架并替换策略权重，可以传入多个 `.b85` 文件。权重位数须与运行框架一致。`risk_labels.hpp` 对短期内可能出现的来镖，分别模拟 16 个方向的走路、冲刺和边走边出手。该模型只用于实验。

## 验证与筛选

```bash
python3 check_networks.py
python3 sweep.py build/candidate.cpp --opp 1 2 player.cpp --rounds 8 --tag grid
python3 evaluate.py build/candidate.cpp player.cpp o1 o2 --seed 618341 --rounds 20 --tag verify --workers 3
```

- `check_networks.py` 用确定的合成权重，在 NumPy 和 C++ 中分别计算同一批量化网络的输出，检查 8 位和 6 位数据格式。
- `sweep.py` 与 `duel.cpp` 在同一个进程内运行两方。它适合快速选参数，无法独立测量对局的 CPU、内存和超时。`--opp` 支持两版 Astra 的编号及本项目其他带 `jd::Pilot` 的 C++ 文件。
- `evaluate.py` 按开发包编译参数启动独立裁判进程，保留换边成对的样本来估计抽样误差。每轮 12 局。使用新的种子复测后再比较结果。
- `pack.py` 对权重按输出通道量化，保留浮点偏置和缩放因子，生成只依赖 `dart.hpp` 和标准库的源码。`--encoded` 可另存供本地批量对局使用的策略权重。

### 打包参数顺序

`--params` 接受以下位置参数，未填写的尾部按 0 处理。

| 位置 | 作用 |
| --- | --- |
| 1–4 | 偏离历史瞄准方向、近距离出手、收窄出手角度、横向移动的权重 |
| 5–8 | 方向预测混合系数、主动出手门槛、撤销出手门槛、对手空手时的门槛变化 |
| 9–12 | 风险模型对走路、冲刺、出手的调整幅度，以及取消高风险出手的门槛 |

`pack.py` 也接受 `--temperatures 0.35 0.25` 和 `--biases 0 0 0`，分别设置移动和动作温度，以及出手、冲刺和近战的偏置。温度为零时取分数最高的动作。

若使用 `sweep.py --cases`，传入 JSON 二维数组。每行前七项依次为移动温度、动作温度、出手偏置、冲刺偏置、近战偏置、防御开关、导航开关。第八项可以是备用策略权重的 `.b85` 路径，或用 `"-"` 表示内置权重。后面按表中顺序覆盖打包参数。
