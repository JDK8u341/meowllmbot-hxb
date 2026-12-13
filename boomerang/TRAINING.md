# 训练与打包

在 Linux 或 WSL 的 `boomerang/` 目录执行以下示例。训练需要支持 OpenMP 的 g++、Python 3.10 以上版本、NumPy、PyTorch 和支持 BF16 的 CUDA GPU。直接测试现役 [player.cpp](player.cpp) 只需 Python 标准库、g++ 和开发包。

## 在 WSL 中申请 Colab 实例

如果本地已经配置好 Colab CLI，可以使用 [reserve_gpu.py](reserve_gpu.py) 分次申请一台训练实例。运行该命令会实际申请资源，成功后实例按所选硬件消耗计算单元。

```bash
mkdir -p build
python3 -u reserve_gpu.py jd-training --devices G4 H100 --attempts 25
```

脚本轮流申请指定的设备。遇到 502、503 或 504 时，从等待 75 秒开始，每次增加 10 秒，最长等待 175 秒。申请成功立即输出 `Ready` 并以状态码 0 退出。调用方可以监听脚本退出和标准输出。已达到额度、请求被拒绝、连接超时或出现其他错误时停止重试，先用 `colab sessions` 检查实际分配结果。

在等待期间创建 `build/cancel_request` 可以停止下一次尝试。取消请求不会释放已经分配的实例。保存训练结果后使用 `colab stop -s jd-training` 释放对应实例，再用 `colab sessions` 检查。会话名请与申请时保持一致。

## 自我对弈

```bash
python3 fetch.py --official
mkdir -p build
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared -Ikit env.cpp -o env.so
python3 train.py --threads 12 --games 1024 --seed 341 --iters 1300 --save 100
python3 pack.py check/policy001300.npz -o build/base.cpp --encoded build/base.b85 --equalize
```

`env.cpp` 并行运行裁判，`train.py` 用 PPO 更新策略和价值网络。每轮默认同时运行 1,024 局，每局取 64 步、两个座位，共 131,072 次动作决策。初期部分训练局从较近的随机位置开始，最终评测使用官方初始条件。

默认两个座位都使用当前策略。加 `--variety 1` 后，每四个环境中三个给一个座位加入随机走位、出手和预判偏好。PPO 更新仅取其余座位采样的动作。`--resume check/last.pt` 可以恢复训练，`--iters` 是目标总轮数。只加载自己可信的检查点。保留模型前可在输出目录创建空文件 `halt`，当前轮训练结束时保存并退出。续训前应移走这个文件。

## 用旧策略和官方 AI 陪练

运行下例前，完成上面的自我对弈，确保 `check/` 里有第 400、800、1,000 和 1,300 轮的策略。固定对手池只使用自己训练的检查点。`--init_actor` 只初始化策略，价值网络和优化器从头开始。恢复整个训练状态请使用 `--resume`。每次修改 `env.cpp` 或编译宏后都要重新编译共享库。

```bash
mkdir -p build/pool
cp check/policy000400.npz check/policy000800.npz check/policy001000.npz check/policy001300.npz build/pool/
python3 check_league.py
g++ -std=c++17 -O3 -march=native -fPIC -fopenmp -shared -Ikit \
  '-DJD_TRAIN_PLAYER="player.cpp"' -DJD_ASTRA env.cpp -o env.so
python3 train.py --threads 12 --games 1024 --seed 348 --variety 1 \
  --league build/pool --init_actor check/policy001300.npz --out build/league \
  --iters 2700 --save 100 --decay 2600 --mix .22 --shape .48 --ent .0045 --lr .00028
```

- `league.py` 同时计算多份历史策略，按座位替换对手的输出。旧策略数量要能整除固定对手座位数，默认 1,024 个环境有 768 个这样的座位。另有 256 个环境让两边都使用新策略。训练损失只使用新策略的动作。
- `JD_TRAIN_PLAYER` 可以指向本仓库打包出的、含方向预测模型的 C++ 文件。当前策略自己决定是否出手，出手方向交给该文件中的固定模型调整。省去此选项时，初始对弈和训练使用普通解码器。
- `JD_ASTRA` 在开启 `--variety 1` 时生效。每 16 个环境中有两个使用 Astra，随机选择团队终版或海选版。每个模拟环境有独立的对手状态。只在训练期间编入官方 AI。
- 用 `-DJD_ROSTER` 替换 `-DJD_ASTRA` 可把官方陪练比例从 1/8 提到 1/4，并加入 Carbon 团队终版和 Fable 海选版。只有从 `fetch.py --official` 获得的四位官方对手参与这个训练模式。
- `-DJD_TRAIN_SAFETY` 与 `JD_TRAIN_PLAYER` 搭配使用，在训练中给学习者和历史策略启用参赛程序的短期防守推演。模拟器按座位保存动作历史，每步使用该座位能看到的观测。直接对打的官方程序保留自己的全部决策。
- 训练日志中的 `vs_rivals` 包括所有固定对手和带风格偏置的对手，`vs_official` 只统计其中的官方 AI。两者都是近期练习得分率，受自定义起点和动作采样影响。上线前要在正常初始条件下重新测评。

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

`generate.py` 默认用本仓库的 `player.cpp` 作为运行框架并替换策略权重，可以传入多个 `.b85` 文件。第 3 版框架需要 8 位权重和 `--equalize`。用 `--player build/experiment.cpp` 更换框架时，要保证打包 `.b85` 和框架的 `--bits`、`--equalize` 设置相同。`risk_labels.hpp` 对短期内可能出现的来镖，分别模拟 16 个方向的走路、冲刺和边走边出手。该模型只用于实验。

## 验证与筛选

```bash
python3 check_networks.py
python3 sweep.py build/candidate.cpp --opp 1 2 player.cpp --rounds 8 --tag grid
python3 evaluate.py build/candidate.cpp player.cpp o1 o2 --seed 618341 --rounds 20 --tag verify --workers 3
```

- `check_league.py` 分别运行固定策略池和独立的全精度参考模型，校验历史策略分配和所有学习座位的输出。
- `check_networks.py` 用确定的合成权重，在 NumPy 和 C++ 中分别计算同一批量化网络的输出，检查 8 位和 6 位数据格式。
- `sweep.py` 与 `duel.cpp` 在同一个进程内运行两方。它适合快速选参数，无法独立测量对局的 CPU、内存和超时。`--opp` 可用两版 Astra 的编号及本项目其他带 `jd::Pilot` 的 C++ 文件。同进程模式下对阵 Sol 时出现过内存错误，与扩展对手对打请使用下方独立进程模式。
- `evaluate.py` 按开发包编译参数启动独立裁判进程和两个选手进程，保留换边成对的样本来估计抽样误差。默认每轮 12 局。`--maps stonecircle` 会只打石阵的两局，使用和全地图赛程相同的种子。`--stage` 先把编译好的静态程序复制到临时文件系统并核对字节，适用于在 WSL 上比较两种文件路径的测时结果。它不会修改 CPU 上限或裁判规则。
- `ablate.py` 生成只关闭瞄准、导航、防守中的一项或全部关闭的对照文件。保留权重、温度和其他设置。每个版本运行相同的换边赛程。
- `verify_runs.py` 校验两次测试中选手、对手、地图、种子、座位的对应关系。对出现过故障或回放摘要不同的局逐个复测，默认每局五次。全部复测均无故障且摘要完全一致时，使用首次复测的结果。如果仍有分歧，脚本记录问题并以非零状态退出。原始文件留在 `reports/`。也可只输入一个标签，用 `--threshold-ms 4.5` 同时筛选本方常规步耗时达到 4.5 毫秒的对局。完整命令见[模块对照实验](../RESULTS.md#模块对照实验)。
- `pack.py` 对权重按输出通道量化，保留浮点偏置和缩放因子，生成只依赖 `dart.hpp` 和标准库的源码。`--equalize` 为每个模型首层的每个输入额外存储一个缩放因子，以降低不同量级的输入共享一个量化范围时的精度损失。使用三个模型时会多占约 3,800 个字符。`--encoded` 可另存供本地批量对局使用的策略权重。

### 打包参数顺序

`--params` 接受以下位置参数，未填写的尾部按 0 处理。

| 位置 | 作用 |
| --- | --- |
| 1–4 | 偏离历史瞄准方向、近距离出手、收窄出手角度、横向移动的权重 |
| 5–8 | 方向预测混合系数、主动出手门槛、撤销出手门槛、对手空手时的门槛变化 |
| 9–12 | 风险模型对走路、冲刺、出手的调整幅度，以及取消高风险出手的门槛 |

`pack.py` 也接受 `--temperatures 0.35 0.25` 和 `--biases 0 0 0`，分别设置移动和动作温度，以及出手、冲刺和近战的偏置。温度为零时取分数最高的动作。

若使用 `sweep.py --cases`，传入 JSON 二维数组。每行前七项依次为移动温度、动作温度、出手偏置、冲刺偏置、近战偏置、防御开关、导航开关。第八项可以是备用策略权重的 `.b85` 路径，或用 `"-"` 表示内置权重。后面按表中顺序覆盖打包参数。

## 最后一轮训练记录

最终策略从自我对弈开始，再加入旧版本、官方 AI 和参赛程序的短期防守推演。表中的轮数只用于区分各次运行。不同分支会从相同策略分别开始训练。

| 训练阶段 | 起始状态 | 结束轮数 | 种子 | 并行对局 / CPU 线程 | 学习率 / 熵系数 | 随机起点比例参数 / 塑形系数 / 衰减轮数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 初期自我对弈 | 随机初始化 | 3,183 | 341 | 1,024 / 12 | .00048 / .0040 | .45 / .90 / 4,500 |
| 多种风格 | 恢复第 3,183 轮的完整状态 | 10,200 | 342 | 1,024 / 12 | .00039 / .0050 | .31 / .54 / 7,800 |
| 固定旧策略 | 多种风格第 4,500 轮 | 3,100 | 345 | 2,048 / 32 | .00029 / .0045 | .29 / .46 / 2,900 |
| 引入 Astra | 多种风格第 4,500 轮 | 2,700 | 348 | 1,024 / 40 | .00028 / .0045 | .22 / .48 / 2,600 |
| 四个官方对手和防守推演 | 引入 Astra 第 1,400 轮 | 1,750 | 361 | 1,024 / 42 | .00022 / .0038 | .20 / .35 / 1,700 |

前两行运行在 NVIDIA L4 上，后三行使用 RTX PRO 6000 Blackwell。共同参数为每局截取 64 步，每轮做 3 遍 PPO 更新，折扣系数 .997，GAE 系数 .96。小批量大小通常为 8,192，在 2,048 个并行对局下为 16,384。初期之后都开启了 `--variety 1`。最后三行只加载起始策略，重新初始化价值网络和优化器。

固定对手的来源如下。轮数低于 3,183 的初期模型来自第一行，其余基础模型来自第二行。

- 第三行使用基础模型第 1,300、1,900、2,500、3,300、3,900、4,500、6,100、7,000 轮。
- 第四行使用基础模型第 1,300、1,900、3,300、4,500、6,100、7,000 轮，外加第三行第 800 和 2,100 轮。开启 `JD_ASTRA`。
- 第五行使用基础模型第 1,300、4,500、6,100、7,000 轮，第三行第 400、1,000、2,100、3,100 轮，以及第四行第 400、1,000、1,400、2,200 轮。开启 `JD_ROSTER` 和 `JD_TRAIN_SAFETY`。

训练中的固定方向预测模型沿用第 2 版。第三、四行使用该模型的 6 位量化版本，第五行使用第 2 版参赛文件中的 8 位版本。对手池的分配方法在最后一轮改成了固定种子的随机排列，以免某些快照长期落在被官方陪练替代的座位。

要用第 2 版的固定方向预测和防守代码编译最后一轮训练环境，可在包含项目完整历史的仓库中运行以下命令。编译前先运行 `python3 fetch.py --official`。

```bash
mkdir -p build
git show 5b91c15:boomerang/player.cpp > build/v2.cpp
g++ -std=c++17 -O3 -march=native -fPIC -fopenmp -shared -Ikit \
  '-DJD_TRAIN_PLAYER="build/v2.cpp"' -DJD_ROSTER -DJD_TRAIN_SAFETY env.cpp -o env.so
```

### 用已保存的检查点打包

下列路径约定 `build/z1750.npz` 是第五行的最终策略，`build/focus1.npz` 是方向预测模型。已发布的单文件源码包含运行需要的全部权重。原始训练数据和中间检查点留在本地。复现方法和超参数不保证在不同硬件上重训出相同字节。

```bash
python3 pack.py build/z1750.npz --trace build/focus1.npz --equalize \
  --params 0 0 0 0 1 1 0 -o build/z1750.cpp
sha256sum build/z1750.cpp
```

| 文件 | SHA-256 |
| --- | --- |
| 策略 `z1750.npz` | `cb5a087c8ee32a9a68ab7db7c202990401b18dfb9ffddbad0068f104a4fb35cb` |
| 方向预测 `focus1.npz` | `d8763ec9db7c50e304be200e29c014c5f2c654f8442607e107f9e31de431497a` |
| 生成的 `z1750.cpp` | `1f99b42168f9f0babaf1be39129cb326597714b5324461f7efb0c19fbbd8013a` |

## 第二阶段的训练选项

使用 `pack.py --compact` 可以把同一份量化数据每 14 位编码为一个 Unicode 字符。首字符表示末尾的补位数，运行时在初始化阶段还原。用 `python3 check_networks.py` 对比独立的 NumPy 推理结果。手动传入的 `.b85` 仍是 ASCII 格式，可以继续用 `sweep.py` 交叉评测。打包器会同时检查 Unicode 字符数和 UTF-8 字节数。

紧凑版还支持四个附加参数，接在上面的第 12 项后面。

| 位置 | 用法 |
| --- | --- |
| 13 | 1 在对手召回时尝试拦截，2 加入提前走位，3 和 4 还会尝试拦截其他飞行轨迹。加 4 后也尝试用两枚回旋镖的碰撞取得先捡回的机会。 |
| 14 | 1 启用自身召回脱困。大于等于 1000 时，数值也作为对方持镖且自由行动时的主动出手距离上限，单位毫米。 |
| 15 | 有方向预测模型时，正值启用本局已观察轨迹的相似片段匹配。大于等于 100 时，除以 1000 得到额外主动出手的经验分数门槛。 |
| 16 | 1 至 3 允许用走位和冲刺捡回地面上的回旋镖，数值越大越愿意冒险。 |

配合 `JD_TRAIN_PLAYER`、`JD_ROSTER`、`JD_TRAIN_SAFETY` 使用以下编译选项。引用的单文件程序必须包含所需模块，训练使用的每个座位都有独立的记录。

- `JD_ELITE` 加入导航，72% 的训练局不再给固定策略附加随机风格。每 16 个环境中有两个使用官方 AI。再启用 `JD_BALANCED` 可以把官方对手恢复到四分之一。
- `JD_CONTROL` 在双方网络输出后加入召回脱困和主动拦截。单独使用时采用第 13 项的模式 3。该模式容易在对方冲刺前过早进入硬直。
- 同时使用 `JD_COUNTER` 时改为模式 2，增加碰撞推演和模式 2 的捡回策略。官方陪练始终使用自己的动作。

`--resume` 会保留优化器和轮数。改变并行对局数后，用本次新增轮数乘以每轮的 `games × horizon × 2` 来计算新采样量。旧版日志的 `steps` 会用新批量重算历史轮数。

### 第 4 版的训练记录

第 4 版在 WSL 的 RTX 4060 Laptop 上训练。两次训练均从第 3 版保存的第 1,750 轮完整状态恢复，并使用 `--games 384 --mb 3072 --variety 1`。每轮 49,152 次动作决策。两次训练共用第 3 版的方向网络。固定对手只用本项目自己的权重。

1. 第一组使用 `JD_ELITE`、`JD_CONTROL` 与四位官方 AI。种子 1313，5 线程，学习率 0.00026，熵系数 0.0027，随机起点系数 0.20，塑形系数 0.24，衰减到第 3,200 轮。旧策略池取引入 Astra 第 1,400 轮，以及第 3 版训练第 500、900、1,200、1,500、1,600、1,700、1,750 轮。保留本组第 1,900、2,000、2,100 轮作为下一组对手。第一组学会了连续冲刺接近战，但在线上试打的 12 局里只赢了 1 局。
2. 第二组补上 `JD_COUNTER` 与 `JD_BALANCED`。种子 1324，6 线程，学习率 0.000235，熵系数 0.0032，随机起点系数 0.16，塑形系数 0.24，衰减到第 3,550 轮。对手池除第一组的三份权重，还包括引入 Astra 第 1,400 轮，以及第 3 版训练第 900、1,500、1,700、1,750 轮。第 4 版使用这次训练的第 1,900 轮。

在 `boomerang/` 目录使用配套的本地检查点打包。使用 Git 历史中的 `c0afe74` 版本校验。这里只需要第 3 版原有的方向预测权重。

```bash
python3 pack.py build/p2/c1900.npz --trace build/focus1.npz --compact --equalize \
  --params 0 0 0 0 1 1 0 0 0 0 0 0 6 3200 390 2 -o build/rebuilt-v4.cpp
git show c0afe74:boomerang/player.cpp | cmp - build/rebuilt-v4.cpp
```

若额外开启 `JD_BOOK`，须同时使用 `JD_COUNTER`、`JD_CONTROL` 和带有方向预测模型的紧凑版程序。此选项仅给历史对手增加本局走位记忆和不同的出手距离门槛，不改变官方陪练。

## 混合对手与短期方向预测

第三组训练在第二组的基础上开启 `JD_BOOK`。从第二组第 2,100 轮的策略参数开始，新建价值网络和优化器。固定对手池共有八个策略，包含前两组各两个，第三版训练第 1,500 和 1,750 轮，以及更早的两个历史检查点。下列命令需要本地留存的参数文件和 CUDA 版 PyTorch。训练使用自建的 `pc.cpp` 和四位官方陪练。

```bash
g++ -std=c++17 -O3 -march=native -Ikit -fopenmp -shared -fPIC '-DJD_TRAIN_PLAYER="build/p2/pc.cpp"' -DJD_BALANCED -DJD_CONTROL -DJD_COUNTER -DJD_BOOK -DJD_ROSTER -DJD_TRAIN_SAFETY -DJD_ELITE env.cpp -o env.so
OMP_WAIT_POLICY=PASSIVE python3 train.py --threads 6 --games 384 --mb 3072 --seed 1376 --variety 1 --league build/p2/mixed --init_actor build/p2/mixed/c2100.npz --out local --iters 1600 --save 100 --decay 1520 --mix .17 --shape .28 --ent .0035 --lr .000175 --hours 1.0 --log 25
```

独立实验在第 4 版裁判环境下生成了 19,200 局自对弈。`--competitive` 让双方主要使用新版本的防守、召回控制和走位记忆。对手最早在出手后第 5 步看到动作，若当时手中有镖且能行动，第 6 步即可完成格挡。`JD_BLIND` 把第 5 至 7 步对应的训练目标乘以 0.75、0.22、0.08，保留早期命中和对手无法立刻格挡时的分数。训练标签可以看后续位置，推理只用当前观测和历史记录。

导出时用第二组第 1,900、2,600、2,900 轮以及第三组第 200、400、600 轮的策略。用 `python3 pack.py build/p2/c1900.npz --equalize --encoded build/p2/c1900.b85 -o build/temporary.cpp` 的方式导出各 `.b85` 文件，按下列顺序传入。生成器使用第 4 版参赛文件。保留相同出生种子在同一数据分组内。

```bash
git show c0afe74:boomerang/player.cpp > build/p2/ct1900.cpp
python3 generate.py --competitive --player build/p2/ct1900.cpp --games 19200 --seed 3414523 --workers 4 --output build/games.gz build/p2/{c1900,c2600,c2900,p200,p400,p600}.b85
g++ -std=c++17 -O3 -march=native -Ikit -DJD_BLIND samples.cpp -o build/blind
gzip -cd build/games.gz | build/blind build/train.bin 3 both build/test.bin
python3 train_trace.py --data build/train.bin --validation build/test.bin --epochs 40 --seed 1341 --out build/p2/blind.npz
```

共 1,579,870 条样本。第 40 轮验证集输出的平均标签分为 0.3358，参照方向为 0.1961。标签分只用于比较方向选择，还需独立裁判实测对局得分。快速同进程测试曾在与第 6 位官方陪练对战时报内存错误，建议直接用 `evaluate.py` 进行独立进程对战。

## 轮换历史策略

`train.py` 支持在训练过程中加入最近学到的打法。默认 `--rotate_slots 0` 保持对手池固定。启用时，按文件名排序，取前几个位置循环替换，每隔 `--rotate_every` 轮复制当前策略。其余位置始终保留初始对手。轮换按训练批次进行，可能发生在一局中途。复制写入已分配的张量，CUDA Graph 的指针保持不变。对手池状态不写入 `last.pt`，恢复时从指定的目录重新加载。

`--rival_scale` 仅调整固定对手采样温度，默认 1。例如设为 0.64，会把温度范围从 0.30 至 1.00 改为 0.192 至 0.64。运行 `python3 check_league.py` 检查轮换后对手的输出、未被替换的对手、训练方的输出和张量地址。

## 第 5 版打包

第 5 版用第三组第 400 轮和第 1,300 轮的策略。开局只依据格子类型选择一次，整局网络不变。若坑数超过格子总数的三分之一，使用第 400 轮，移动和动作温度为 0.35、0.25，出手偏置加 1，最后四个战术参数为 6、3500、380、2。否则使用第 1,300 轮以及命令行配置。两种模式共用旧方向预测网络。短期预测实验在部分对手上有收益，对四位留作测试的官方陪练平均表现下降，因此未进入第 5 版。

```bash
python3 pack.py build/p2/p1300.npz --trace build/focus1.npz --equalize --compact --params 0 0 0 0 1 1 0 0 0 0 0 0 6 3200 390 2 --temperatures .65 .5 --island-policy build/p2/p400.npz -o build/rebuilt-v5.cpp
git show 758d3fc:boomerang/player.cpp | cmp - build/rebuilt-v5.cpp
```

## 第 6 版训练与打包

采用上文混合对手训练的第 1,300 轮策略初始化。保留相同的训练环境编译选项和方向模型，重新初始化优化器与价值网络。这一轮训练用本地 RTX 4060 Laptop，完成 1,600 轮，共 78,643,200 次动作决策。使用本地对手目录，按文件名依次为第一组第 2,100 轮，第二组第 1,900、2,900 轮，第三组第 200 轮，第二组第 2,600 轮，以及第三组第 400、1,100、1,300 轮。前四项循环更新。对手池初始文件名前缀为 0 到 7，后缀为组名与轮次，如 `7-p1300.npz`。

```bash
OMP_WAIT_POLICY=PASSIVE python3 train.py --threads 6 --games 384 --mb 3072 --seed 1525 --variety 1 --league build/p2/roster --init_actor build/p2/roster/7-p1300.npz --rotate_slots 4 --rotate_every 100 --rival_scale .64 --out local --iters 1600 --save 100 --decay 1600 --mix .22 --shape .11 --ent .0031 --lr .00019 --hours .78 --log 25
python3 pack.py build/p2/r1600.npz --trace build/focus1.npz --compact --equalize --params 0 0 0 0 1 1 0 0 0 0 0 0 6 4700 460 2 --temperatures .45 .30 --biases .5 0 0 -o build/rebuilt-v6.cpp
git show 717017a:boomerang/player.cpp | cmp - build/rebuilt-v6.cpp
```

本地留存的 `r1600.npz` 是 `local/policy001600.npz` 的副本，SHA-256 为 `c9875184f700194cf7e28f8dada370195cc7afcd2f6005706e692346613533c7`。训练可复用前述方法，重新训练时具体权重会有差异。该版在所有地图上使用同一个策略，将对手空闲且手中有镖时的出手距离上限放宽到 4,700，并恢复本局走位匹配。

## 第 7 版打包

第 7 版把第 3 版的策略和方向权重与第 4 版的战术代码组合。此前本地复测用的 Shield 就是这一版本。与第 3 版相比，网络结构和参数不变，导出时改用紧凑编码。开局载入一次，随后以相同的输入尺度运行。与第 4 版相比，训练检查点不同，战术参数相同。

以下命令使用私有训练归档中的两个文件。在第 3 版的原归档中，策略文件路径是 `build/z1750.npz`，第 7 版归档中为 `build/p2/v3/z1750.npz`。

```bash
python3 pack.py build/p2/v3/z1750.npz --trace build/focus1.npz --compact --equalize --params 0 0 0 0 1 1 0 0 0 0 0 0 6 3200 390 2 -o build/rebuilt-v7.cpp
git show 0331906:boomerang/player.cpp | cmp - build/rebuilt-v7.cpp
```
