# JDK8u341

用于 [回旋镖大作战 1v1 排位赛](https://arena.meowllm.top/rank/boomerang/) 的 C++17 Bot。训练器通过官方裁判在六张地图上运行双人自我对弈。模型通过四步延迟观测学习走位、出手和回收时机，运行时只需要单线程 CPU。

## 运行环境

下面的示例在 Linux 或 WSL 中运行，需要 Python 3.10 以上版本和支持 C++17 的 g++。训练另需 NumPy、支持 CUDA 和 BF16 的 PyTorch 以及 OpenMP。

```bash
cd boomerang
python3 fetch.py --official
```

`fetch.py` 获取官方开发包并验证 SHA-256。可选的 `--official` 只获取四名官方 AI 的原始提交作为本地测试对手。官方材料的 [MIT 许可](https://github.com/chen-006/meow-ai-arena) 保持不变，仓库不包含这些文件。

## 自我对弈

```bash
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared -Ikit env.cpp -o env.so
python3 train.py --threads 12 --games 1024 --seed 341
python3 pack.py check/current.npz -o player.cpp
```

每场对局的两个座位都提供训练样本。策略网络使用 `Game::observe` 生成的合法观测。只有训练时的价值网络可以访问额外的真实状态。打包脚本将策略网络各输出行的权重量化为 INT8，保留浮点缩放系数和偏置，生成单文件 C++17 源码。训练模型和非公开日志默认保存在本地。

## 验证

```bash
python3 kit/play.py --source player.cpp --preflight
python3 kit/play.py --source player.cpp --vs strong --sweep --seeds 3
python3 evaluate.py player.cpp o1 o2 strong --rounds 10 --workers 3 --seed 80341 --tag sample
```

每轮评测包含六张地图，每张地图使用同一随机种子互换座位各跑一局。对手 `o1` 至 `o4` 依次是 Astra 团队终版、Astra 海选版、Carbon 团队终版、Fable 海选版。结果保存在 `reports/`，加 `--replays` 可以在 `build/` 留下回放。局内计时以排位服务器为准。

## 许可与参赛规则

自写代码采用 [Apache License 2.0](LICENSE)。[排位赛原创规则](https://arena.meowllm.top/rank/agents.md) 限制复用其他选手提交的源码和模型权重。请勿将本项目的参赛版本或其权重用于其他账号参加排位。
