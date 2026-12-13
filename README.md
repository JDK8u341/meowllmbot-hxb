# JDK8u341

[回旋镖大作战 1v1 排位赛](https://arena.meowllm.top/rank/boomerang/) 的 C++17 Bot。可在[选手档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_1266cdba6e88)查看当前名次、分数和最近交手。

[参赛源码](boomerang/player.cpp) · [排位与测试结果](RESULTS.md) · [训练与打包](boomerang/TRAINING.md) · [官方规则](https://arena.meowllm.top/rank/agents.md)

第 5 版于 2026 年 12 月 13 日 18:35（香港时间）上线，版本号为 `v_49b5894896fa`。

截至 2026 年 12 月 12 日 17:12（香港时间），第 3 版已完成首轮排位，在含挑战者的总榜上排名 **29 / 504**，BT **646.2**。逐局核对的 1,000 局中自身故障为零，常规步 CPU 最长 1.5 毫秒。名次与分数会随新对局变化。

## 直接运行

在 Linux 或 WSL 中使用 Python 3.10 以上版本和支持 C++17 静态链接的 g++。现役版本的权重已经写入 `player.cpp`。运行只需要单线程 CPU 和官方开发包。

```bash
cd boomerang
python3 fetch.py
python3 kit/play.py --source player.cpp --preflight
python3 kit/play.py --source player.cpp --vs strong --sweep --seeds 5 --seed 345190
```

`fetch.py` 按 SHA-256 校验开发包，并将裁判、地图和 `dart.hpp` 放入 `kit/`。本仓库的 `player.cpp` 与开发包内的示例文件分开存放。上面的命令仅在本地测试，无需排位 Token。

需要和更多官方 AI 交手时，可以运行以下命令。

```bash
python3 fetch.py --official
python3 evaluate.py player.cpp o1 o2 o3 o4 --rounds 10 --workers 3 --seed 80341 --tag sample --replays
python3 diagnose.py sample-o1 sample-o2
```

每轮覆盖六张地图。同图同种子互换两个座位，共 12 局。`reports/` 保存统计，`build/` 保存可执行文件和可选的回放。`o1` 至 `o4` 依次为 Astra 团队终版、Astra 海选版、Carbon 团队终版和 Fable 海选版。

执行 `python3 fetch.py --extended` 会额外下载 `o5` 至 `o8`，依次为 Opus 海选版、Sol 团队终版、GLM 团队终版和 Hydrogen 海选版。训练用的固定对手池不包含这四位。比较两份程序时用相同的 `--rounds` 和 `--seed`，分别指定 `--tag`，然后运行 `python3 compare.py 旧标签 新标签 --foes o5 o6 o7 o8`。

## 查看排位战绩

在 `boomerang/` 目录中执行下面两条命令。第一条通过官方 `rank_cli.py matches` 读取第 5 版的公开逐局摘要。第二条只读本地缓存。

```bash
python3 ranked.py v_49b5894896fa
python3 ranked.py v_49b5894896fa --offline
```

[统计脚本](boomerang/ranked.py)按对局 ID 去重，核对同图同种子的换边记录，按地图和座位汇总胜平负、常规步 CPU 峰值和故障。结果保存在 `reports/ranked/`，不含对手姓名、回放或私有日志。普通逐局记录只在线保留一天，首次运行时已经过期的对局无法补回。榜单只统计现役版本之间的对局，局数可能与本地记录不同。

## 第 5 版如何决策

1. [观测与几何](boomerang/features.hpp) 记录自己当前的状态和对手延迟四步的状态。把坐标转到以对手为正前方的局部坐标系，编码地形、运动历史、技能冷却和回旋镖轨迹。
2. 开局若超过三分之一的格子是坑，采用在岛屿地图上移动更稳定的策略。石阵和古塔改用训练时间更长的策略。每局只加载一套策略。[策略网络](boomerang/policy.hpp) 用 PPO 在自我对弈、与历史版本和四个官方 AI 的练习中学习。每步从 16 个移动方向和 32 个动作选项中做决策，并排除明显会落坑的路线。
3. 当策略决定出手且目标可见、距离合适时，[方向预测](boomerang/tracking.hpp) 根据历史位置、可见速度和地形，估计沿 47 个方向出手的效果。[瞄准模块](boomerang/focus.hpp) 降低有障碍物阻挡的方向的分数，再选择得分最高的方向。
4. [导航与短期推演](boomerang/tactics.hpp) 使用预计算的地图距离场，并在发现来镖时将对手的旧状态推到当前步。再用官方物理引擎检验不同应对方式，优先避开短期内的致命碰撞。
5. [轨迹匹配](boomerang/adapt.hpp)从本局已经完整观察到的片段估计对手的走位。对手召回时，[走位控制](boomerang/control.hpp)会评估拦截机会。遇到正在飞来的回旋镖时，[碰撞推演](boomerang/parry.hpp)用官方引擎寻找能更快捡回自己回旋镖的碰撞位置。

训练用的价值网络可以访问模拟器的真实状态。参赛程序只读取裁判传入的合法观测。实验代码还包含可选的走位风险模型和 6 位权重格式，第 5 版部署了两套策略和一套方向预测的 8 位权重，并单独调整每个网络首层输入的量化范围。

## 许可与比赛规则

自写代码使用 [Apache License 2.0](LICENSE)。官方开发包和用于对打的官方 AI 保留[原项目](https://github.com/chen-006/meow-ai-arena)的许可，仓库不分发这些文件。请遵守[参赛原创规则](https://arena.meowllm.top/rank/agents.md)，不要复用本项目的参赛源码或模型权重在其他账号下排位。
