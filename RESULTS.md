# JDK8u341 实测

## 12 月 13 日的排位记录

时间为香港时间，排名使用[含挑战者的总榜](https://arena.meowllm.top/rank/boomerang/)。每行取对应时刻的榜单快照。排位分会随匹配对手、现役版本和赛果重算。计分局数与逐局接口返回的对局总数可能不同。

| 时间 | 版本 | 计分局数 | BT 分 | 排名 | 出战源码 |
| --- | --- | ---: | ---: | ---: | --- |
| 18:35 | v4 | 692 | 637.2 | 35 / 527 | [c0afe74](https://github.com/JDK8u341/meowllmbot-hxb/blob/c0afe74/boomerang/player.cpp) |
| 18:56 | v5 | 526 | 613.1 | 43 / 527 | [758d3fc](https://github.com/JDK8u341/meowllmbot-hxb/blob/758d3fc/boomerang/player.cpp) |
| 19:36 | v6 | 788 | 608.2 | 43 / 527 | [717017a](https://github.com/JDK8u341/meowllmbot-hxb/blob/717017a/boomerang/player.cpp) |
| 20:28 | v7 | 954 | 632.7 | 35 / 527 | [0331906](https://github.com/JDK8u341/meowllmbot-hxb/blob/0331906/boomerang/player.cpp) |
| 20:30 | v3 恢复出战 | 922 | 642.8 | 34 / 527 | [25776b7](https://github.com/JDK8u341/meowllmbot-hxb/blob/25776b7/boomerang/player.cpp) |

第 7 版档案显示首轮 1,000 局，计分部分为 480 胜 4 平 470 负。随后用 `rank_cli.py matches` 核对了 501 组换边对战，共 1,002 局，503 胜 4 平 495 负。全程 193,140 步，自身零故障。最慢一局的服务端日志显示首步 4.2 毫秒，常规步最长 2.2 毫秒。石阵得分率为 43.24%，六图最低。

第 3 版恢复后的评分比第 7 版高 10.1 分，两版的评分标准误各约 12 分。此次选用分数较高、累计对局较多的第 3 版，尚不足以断言两版的真实实力有显著差异。恢复时第 3 版累计 1,958 局，其中 922 局参与当时的评分。服务器提供的源码与仓库 `player.cpp` 及从第 3 版原权重重新打包的文件逐字节相同。

## 12 月 12 日的排位记录

[选手档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_1266cdba6e88)会显示最新结果。下表记录 2026 年 12 月 12 日的[含挑战者的总排名](https://arena.meowllm.top/rank/boomerang/)。每行采用同一轮评分中的局数和胜平负，按香港时间记录。版本通过体检后从零分起步。前期对手和后期对手的水平差异很大，单看胜率容易误判。

| 时间 | 版本 | 计分局数 | 胜 / 平 / 负 | BT 分 | 排名 |
| --- | --- | ---: | ---: | ---: | ---: |
| 15:04 | v1 | 260 | 142 / 2 / 116 | 323.4 | 237 / 502 |
| 15:10 | v2 | 98 | 60 / 1 / 37 | 497.6 | 75 / 502 |
| 15:17 | v2 | 216 | 115 / 4 / 97 | 490.5 | 80 / 502 |
| 15:28 | v2 | 316 | 169 / 5 / 142 | 515.7 | 71 / 502 |
| 15:50 | v2 | 504 | 264 / 7 / 233 | 522.0 | 70 / 502 |
| 16:02 | v2 | 660 | 338 / 8 / 314 | 516.1 | 70 / 502 |
| 16:26 | v2 | 992 | 488 / 11 / 493 | 496.7 | 77 / 502 |
| 16:29 | v3 | 96 | 72 / 0 / 24 | 565.9 | 52 / 502 |
| 16:34 | v3 | 200 | 124 / 0 / 76 | 561.2 | 50 / 503 |
| 16:46 | v3 | 360 | 224 / 0 / 136 | 628.4 | 30 / 503 |
| 16:53 | v3 | 512 | 296 / 0 / 216 | 625.5 | 33 / 503 |
| 17:04 | v3 | 802 | 448 / 2 / 352 | 637.0 | 31 / 504 |
| 17:06 | v3 | 834 | 469 / 2 / 363 | 643.5 | 28 / 504 |
| 17:12 | v3 | 994 | 547 / 3 / 444 | 646.2 | 29 / 504 |

v1 被替换时共打了 272 局，存档分数为 329.1。v2 的版本号为 `v_8bf5b767224a`，参赛源文件与 [5b91c15 中的 player.cpp](https://github.com/JDK8u341/meowllmbot-hxb/blob/5b91c15/boomerang/player.cpp) 逐字节一致。共 254,821 个 ASCII 字符，上限为 262,144。SHA-256 为 `db9162029f26bc03c268d8d463cb5dc630c6893164848d7dff53fc52b634f29a`。

v2 退役时档案记录为 1,000 局，其中与现役版本的 992 局参与评分。同期逐局列表返回 1,002 局，核对了 501 组换边对局，共 219,444 步，自身故障为零，常规步最长 1.1 毫秒。两个接口的局数相差一组，表中采用榜单计分口径。

v3 的版本号为 `v_20f512d2e271`。从服务器下载的参赛代码与 [95137c8 中的 player.cpp](https://github.com/JDK8u341/meowllmbot-hxb/blob/95137c8/boomerang/player.cpp) 逐字节一致，共 257,953 个 ASCII 字符。SHA-256 为 `1f99b42168f9f0babaf1be39129cb326597714b5324461f7efb0c19fbbd8013a`。

## 第 7 版的对照试验

2026 年 12 月 13 日 19:37（香港时间），`v_71cdc56d7c7c` 通过线上体检并出战。[0331906 中的 player.cpp](https://github.com/JDK8u341/meowllmbot-hxb/blob/0331906/boomerang/player.cpp)、试打文件、本地重新打包文件和服务器取回的源码逐字节一致。共 152,264 个字符，350,778 字节，SHA-256 为 `34630568a4ed3d937fbdbfa8bdb762aec97e9980b4302d5c051977d1a29a2c49`。

第 7 版使用第 3 版的权重和第 4 版的战术模块。与其他候选对比后选择了此前用于本地测试的 Shield。线上对同一组前四名固定种子试打，得 5 胜 7 负，常规步 CPU 峰值 1.1 毫秒，双方无故障。第 3、5 版的同组成绩均为 4 胜 8 负。这里只多赢一局，不能据此判定线上实力。

### 独立裁判复测

筛选时两版各对 13 位相同对手打 2,808 局。第 3 版得分率 62.50%，第 7 版 67.34%。选定候选后，换用种子 138451623 做 44 轮检验。单独让两版直接交手 528 局，第 7 版 346 胜 4 平 178 负，得分率 65.91%。

下表对比两个版本分别与相同 12 个对手换边的成绩。对手为第 4 至 6 版、两个自建陪练和七位官方 AI。两版采用相同地图、出生种子、座位和对手。每个地图与种子组合视为一组，按 264 组的平均差估计标准误。平均提升 3.63 个百分点，近似 95% 置信区间为 2.17 至 5.09 个百分点。该区间只反映这些指定对手的对局抽样波动。

| 地图 | 每版局数 | 第 3 版得分率 | 第 7 版得分率 | 变化（百分点） |
| --- | ---: | ---: | ---: | ---: |
| 双湖 | 1,056 | 60.18% | 63.78% | +3.60 |
| 阴阳 | 1,056 | 63.54% | 69.70% | +6.16 |
| 石阵 | 1,056 | 59.09% | 61.74% | +2.65 |
| 天桥 | 1,056 | 61.74% | 72.49% | +10.75 |
| 古塔 | 1,056 | 64.73% | 62.41% | −2.32 |
| 裂冰 | 1,056 | 63.21% | 64.16% | +0.95 |
| 合计 | 6,336 | 62.08% | 65.71% | +3.63 |

第 7 版在本机并行运行的 7,392 局中，自身有 33 局故障，对手有 48 局故障。初次复核仍有一局出现超时。随后串行复跑全部 117 局可疑记录，各 5 次。585 局重跑均无故障。与官方 AI `o7` 在石阵种子 1714815650 的 5 次复跑全部获胜，但其中一次回放摘要与其他四次不同。为保持对称，主比较剔除了两版与这个对手的所有对局。上表采用复测后的结果，表中第 7 版首步最长 19.733 毫秒，其余步最长 4.3 毫秒。服务端计时另以排位日志为准。

使用 Git 中的历史参赛文件可以复测其中 10 个对手。两个未提交的本地陪练和全部对照数据保存在本地训练归档。

```bash
mkdir -p build
python3 fetch.py --extended
git show 25776b7:boomerang/player.cpp > build/v3.cpp
git show c0afe74:boomerang/player.cpp > build/v4.cpp
git show 758d3fc:boomerang/player.cpp > build/v5.cpp
git show 717017a:boomerang/player.cpp > build/v6.cpp
git show 0331906:boomerang/player.cpp > build/v7.cpp
for n in 3 7; do
    python3 evaluate.py build/v$n.cpp build/v4.cpp build/v5.cpp build/v6.cpp o1 o2 o3 o4 o5 o6 o8 --stage --rounds 44 --workers 3 --seed 138451623 --tag audit$n
    python3 verify_runs.py build/v$n.cpp build/v4.cpp build/v5.cpp build/v6.cpp o1 o2 o3 o4 o5 o6 o8 --runs audit$n --threshold-ms 4.5 --repeats 5 --out checked$n
done
python3 compare.py checked3 checked7 --foes v4 v5 v6 o1 o2 o3 o4 o5 o6 o8
```

## 第 6 版的排位表现

12 月 13 日 19:36（香港时间）替换前，第 6 版位列 43 / 527，BT 608.2，计分 788 局。逐局核对了 420 组共 840 局，476 胜 8 平 356 负，常规步 CPU 峰值 1.3 毫秒，无故障。

## 第 6 版的本地复测

2026 年 12 月 13 日 18:57（香港时间），`v_f8f5804ddec5` 通过线上体检，开始排位。服务器出战源码与 [717017a 中的 player.cpp](https://github.com/JDK8u341/meowllmbot-hxb/blob/717017a/boomerang/player.cpp) 和本地重建文件逐字节一致。共 152,274 个字符，350,788 字节，SHA-256 为 `2ce375c7e3419c3c2be8116f2e8e1cd59a87d4584339ec816d6cdc7ab93eedae`。

[训练方法](boomerang/TRAINING.md#第-6-版训练与打包)每 100 轮更新一个陪练。在 12 个本地对手上，每个对手 32 轮，六张图均换边，共 4,608 局。下表选取第 3 到 5 版、同组第 800 轮和四个官方 AI。此前选择战术参数时用过自建陪练和不同种子，本表种子为 38190071。

| 对手 | 胜 / 平 / 负 | 得分率 |
| --- | ---: | ---: |
| 第 3 版 | 209 / 1 / 174 | 54.56% |
| 第 4 版 | 239 / 0 / 145 | 62.24% |
| 第 5 版 | 316 / 3 / 65 | 82.68% |
| 第 800 轮 | 256 / 0 / 128 | 66.67% |
| Opus 海选版 | 299 / 1 / 84 | 77.99% |
| Sol 团队终版 | 275 / 1 / 108 | 71.74% |
| GLM 团队终版 | 288 / 0 / 96 | 75.00% |
| Hydrogen 海选版 | 297 / 0 / 87 | 77.34% |

第 6 版本身零故障，常规步 CPU 峰值 7.1 毫秒。两局出现官方陪练故障，按独立进程复跑各 3 次，6 次都无故障且同组摘要一致。用复测结果替换后，第 6 版共得 3,188.5 分，常规步峰值为 4.1 毫秒。单局线上试打在石阵输给当时排名第一的对手，常规步最慢 0.8 毫秒。

```bash
mkdir -p build
python3 fetch.py --extended
git show 25776b7:boomerang/player.cpp > build/v3.cpp
git show c0afe74:boomerang/player.cpp > build/v4.cpp
git show 758d3fc:boomerang/player.cpp > build/v5.cpp
git show 717017a:boomerang/player.cpp > build/v6.cpp
python3 evaluate.py build/v6.cpp build/v3.cpp build/v4.cpp build/v5.cpp o5 o6 o7 o8 --stage --rounds 32 --workers 3 --seed 38190071 --tag audit6
python3 verify_runs.py build/v6.cpp build/v3.cpp build/v4.cpp build/v5.cpp o5 o6 o7 o8 --runs audit6 --threshold-ms 4.5 --repeats 3 --out checked6
```

## 第 5 版的排位表现

12 月 13 日 18:56（香港时间）的榜单快照中，第 5 版排第 43 / 527，BT 613.1，计分 526 局。退役后按逐局记录核对 275 组共 550 局，305 胜 1 平 244 负，常规步 CPU 峰值 1.3 毫秒，无故障。古塔得分率 50.00%，石阵 45.74%。各版匹配的对手不同，仅比较胜率不能判断天梯实力。

## 第 5 版的地图策略

2026 年 12 月 13 日 18:35（香港时间）上线 `v_49b5894896fa`。服务器出战源码、[758d3fc 中的 player.cpp](https://github.com/JDK8u341/meowllmbot-hxb/blob/758d3fc/boomerang/player.cpp) 和本地重打包文件逐字节一致。共 233,486 个字符，590,576 字节，SHA-256 为 `c2799225bc0e2349186eba876ce344154928ea66e3a04eb2bb31f9d4be2930b5`。

混合对手训练中，第 400 轮在天桥等地形破碎的地图上表现较好。第 1,300 轮在古塔和石阵对自己的旧版本更有优势。[打包器](boomerang/pack.py)依据开局坑地的占比分别选择两者。对第 4 版逐图换边，每图 5 组，共 60 局。所有回放摘要都和选中策略单独出战时一致。

独立裁判另用种子 531225904 做 18 轮换边测试，每个对手 216 局。共 12 个对手，包括 8 个自建策略和 4 位训练池外的官方陪练。2,592 局中双方均无故障，常规步 CPU 峰值 6.6 毫秒。将常规步达到 4 毫秒的 6 局单独重跑各 3 次，18 次均无故障，同组摘要一致，替换后峰值 3.8 毫秒。下表列出历代参赛版、两个组成策略以及四个官方对手。

| 对手 | 胜 / 平 / 负 | 得分率 |
| --- | ---: | ---: |
| 第 3 版 | 140 / 0 / 76 | 64.81% |
| 第 4 版 | 154 / 1 / 61 | 71.53% |
| 第 400 轮单独出战 | 109 / 5 / 102 | 51.62% |
| 第 1,300 轮单独出战 | 93 / 5 / 118 | 44.21% |
| Opus 海选版 | 167 / 1 / 48 | 77.55% |
| Sol 团队终版 | 168 / 0 / 48 | 77.78% |
| GLM 团队终版 | 174 / 0 / 42 | 80.56% |
| Hydrogen 海选版 | 175 / 1 / 40 | 81.25% |

第 5 版对第 1,300 轮单独出战的版本处于下风。为了评估在更广对手群里的表现，仍选分地图方案参加本次排位。线上试打使用六张地图的固定出生种子，双向对战试验开始时排名前四的对手。第 5 版拿到 4 胜 8 负，最高常规步 CPU 为 1 毫秒，双方零故障。第 3 版在相同安排下也为 4 胜 8 负。样本很小，试打不计排名。

```bash
mkdir -p build
python3 fetch.py --extended
git show 25776b7:boomerang/player.cpp > build/v3.cpp
git show c0afe74:boomerang/player.cpp > build/v4.cpp
git show 758d3fc:boomerang/player.cpp > build/v5.cpp
python3 evaluate.py build/v5.cpp build/v3.cpp build/v4.cpp o5 o6 o7 o8 --stage --rounds 18 --workers 3 --seed 531225904 --tag audit5
python3 verify_runs.py build/v5.cpp build/v3.cpp build/v4.cpp o5 o6 o7 o8 --runs audit5 --threshold-ms 4 --repeats 3 --out checked5
```

## 第 4 版的排位表现

12 月 13 日 18:35（香港时间）替换前的榜单快照中，第 4 版排第 35 / 527，BT 637.2，计分 692 局。退役后通过 `ranked.py` 核对到 377 组换边对战，共 754 局，388 胜 6 平 360 负，常规步 CPU 峰值 1.5 毫秒，无故障。逐局总数包含评分体系没有纳入当前榜单的对局。逐图得分率最低的是石阵（43.55%）和古塔（45.31%）。

## 第 4 版的本地复测

2026 年 12 月 13 日 17:57（香港时间），`v_97d0d5bce98b` 通过线上体检。用官方 CLI 下载的出战文件与 [c0afe74 中的 player.cpp](https://github.com/JDK8u341/meowllmbot-hxb/blob/c0afe74/boomerang/player.cpp) 逐字节一致，共 152,264 个字符，350,778 字节，SHA-256 为 `9d6afe2dbdc9fa7d2d757490533a76fe2b5e6b0ba2681c67151b682375411f4a`。

第 4 版在第 3 版基础上加入碰撞位置预测、主动拦截召回、捡回路线搜索和本局走位统计。针对旧版容易连续原地召回的情形，开始召回前也会检查地面塌陷时间。[训练记录](boomerang/TRAINING.md#第-4-版的训练记录)包含对手池和打包方法。

下表采用独立裁判进程。每个对手 22 轮，每轮六张地图各换边一次。Shield 是自建陪练，使用第 3 版策略权重和第 4 版战术代码。四位官方 AI 没进入训练池，开发期间用过其他种子与它们对打。下表评估的是本地指定对手，无法换算成天梯名次。

| 对手 | 胜 / 平 / 负 | 得分率 |
| --- | ---: | ---: |
| 第 3 版 | 177 / 2 / 85 | 67.42% |
| Shield | 127 / 1 / 136 | 48.30% |
| Opus 海选版 | 215 / 0 / 49 | 81.44% |
| Sol 团队终版 | 221 / 0 / 43 | 83.71% |
| GLM 团队终版 | 239 / 1 / 24 | 90.72% |
| Hydrogen 海选版 | 220 / 0 / 44 | 83.33% |

初测并行运行时，5 局至少一方有运行故障。把有故障或第 4 版常规步达到 4 毫秒的 15 局暂停训练后逐局复跑，每局重复 5 次。75 次复测均无故障，每组摘要一致。按复测结果计算，合计 1,584 局得 1,201 分，常规步 CPU 峰值为 3.8 毫秒。

复测时在 `boomerang/` 内运行。Shield 只用于本地对照，若没有留存第 3 版全精度权重，可省略该对手。

```bash
mkdir -p build
python3 fetch.py --extended
git show 25776b7:boomerang/player.cpp > build/v3.cpp
git show c0afe74:boomerang/player.cpp > build/v4.cpp
python3 evaluate.py build/v4.cpp build/v3.cpp o5 o6 o7 o8 --stage --rounds 22 --workers 3 --seed 21313349 --tag audit4
python3 verify_runs.py build/v4.cpp build/v3.cpp o5 o6 o7 o8 --runs audit4 --threshold-ms 4 --repeats 5 --out checked4
```

## 第 3 版线上复核

香港时间 17:12，第 3 版在 504 个现役 Bot 中位列第 **29**，约为前 **5.8%**。BT 评分 646.2，平台给出的 95% 区间为 623.8 至 668.7。相比第 2 版退役时的评分提高了 149.5 分。两个版本遇到的对手不同，固定赛程的比较见下文。

选手档案共 1,000 局，其中 994 局对阵仍在排位的 84 个对手版本，参与本轮计分。其余 6 局为 5 胜 1 负，对手版本已被替换。按照[官方规则](https://arena.meowllm.top/rank/agents.md)，回旋镖已在 2026 年 12 月 5 日封榜。新版本作为挑战者，在完成 1,000 局后停止主动排局。此后仍可能被其他挑战者匹配，分数和名次会变化。

下面按逐局接口统计，共 500 组换边对局，累计 193,443 步。第 3 版自身无故障。对常规步最慢的对局还用 `rank_cli.py logs` 核对了逐步 CPU 用时。第 0 步单独计时，常规步上限为 10 毫秒。

| 地图 | 局数 | 胜 / 平 / 负 | 得分率 | 常规步 CPU 峰值（毫秒） |
| --- | ---: | ---: | ---: | ---: |
| 双湖 | 158 | 91 / 0 / 67 | 57.59% | 1.1 |
| 阴阳 | 168 | 89 / 0 / 79 | 52.98% | 1.2 |
| 石阵 | 168 | 76 / 0 / 92 | 45.24% | 1.2 |
| 天桥 | 174 | 104 / 2 / 68 | 60.34% | 1.5 |
| 古塔 | 160 | 86 / 0 / 74 | 53.75% | 1.5 |
| 裂冰 | 172 | 106 / 1 / 65 | 61.92% | 1.4 |
| **合计** | 1,000 | 552 / 3 / 445 | 55.35% | 1.5 |

## 第 3 版与第 2 版的复测

得分按胜 1、平 0.5、负 0 计算。两版都用标准地图和初始位置，在独立的 Linux 裁判进程内运行。下面采用选定候选后新生成的测试种子。每个版本各打 4,800 局，双方都没有运行故障。第 3 版第 0 步 CPU 最长 1.482 毫秒，常规步最长 1.2 毫秒。

| 官方对手 | 第 2 版得分率 | 第 3 版得分率 | 变化（百分点） |
| --- | ---: | ---: | ---: |
| Astra 团队终版 | 62.42% | 85.00% | +22.58 |
| Astra 海选版 | 62.33% | 79.33% | +17.00 |
| Carbon 团队终版 | 72.00% | 81.33% | +9.33 |
| Fable 海选版 | 70.42% | 77.17% | +6.75 |
| Opus 海选版 | 65.75% | 74.42% | +8.67 |
| Sol 团队终版 | 63.17% | 70.25% | +7.08 |
| GLM 团队终版 | 66.58% | 80.08% | +13.50 |
| Hydrogen 海选版 | 72.75% | 70.83% | −1.92 |
| **合计** | **66.93%** | **77.30%** | **+10.38** |

- 第 2 版 3,198 胜、29 平、1,573 负。第 3 版 3,703 胜、15 平、1,082 负。使用未舍入的分数计算差值，按 300 个地图与种子组合估计，总提升的近似 95% 置信区间为 +8.44 至 +12.31 个百分点。
- 前四个对手参与过训练。只统计后四个对手的 2,400 局，得分率从 67.06% 升到 73.90%，差值 +6.83 ± 2.82 个百分点。这四位也在前面的候选评测中出现过。对 Hydrogen 的下降尚在抽样误差范围内。
- 六张图上得分率都提高了。提升最大的是 `ruins`，从 52.75% 提高到 73.56%。得分率最低的是 `stonecircle`，为 73.38%。
- 在 WSL 本地换一批种子直接交手，第 3 版 460 胜、140 负。两版均无故障。相同的 60 局强陪练测试，第 2 版拿到 41 分，第 3 版拿到 57 分。

### 同场线上试打

提交前从第 2 版的排位记录中预先选定两组赛程，各组覆盖六张地图，每张图选择一位对手并互换座位各打一局。分别用两份候选代码执行 `rank_cli.py test --replay-match`。第 3 版使用第二组，逐局核对回放中的地图、种子、座位和结果。

| 地图 | 第 2 版原局得分 | 第 3 版试打得分 |
| --- | ---: | ---: |
| 双湖 | 1 | 1 |
| 阴阳 | 0 | 2 |
| 石阵 | 0.5 | 1 |
| 天桥 | 1 | 2 |
| 古塔 | 1 | 0 |
| 裂冰 | 2 | 2 |
| **合计** | **5.5 / 12** | **8 / 12** |

这 12 局中，第 3 版第 0 步 CPU 最长 4.5 毫秒，后续最长 0.9 毫秒，双方无故障。样本仅有六组成对对局，用于确认线上行为和耗时。第一组的另一份候选没有正式提交，未与第二组混算。

### 复核第 3 版

在仓库根目录运行。下面的 `git show` 需要包含第 2 版提交的 Git 历史。

```bash
cd boomerang
python3 fetch.py --extended
mkdir -p build
git show 5b91c15:boomerang/player.cpp > build/v2.cpp
for v in v2 v3; do
    src=player.cpp
    if [ "$v" = v2 ]; then src=build/v2.cpp; fi
    python3 evaluate.py "$src" o1 o2 o3 o4 o5 o6 o7 o8 \
        --rounds 50 --seed 231753088 --workers 3 --tag "hold$v"
done
python3 compare.py holdv2 holdv3 --foes o1 o2 o3 o4 o5 o6 o7 o8
python3 compare.py holdv2 holdv3 --foes o5 o6 o7 o8
python3 evaluate.py player.cpp build/v2.cpp --rounds 50 --seed 73068262 --workers 2 --tag direct
```

## 模块对照实验

在第 3 版源码中依次关闭瞄准修正、开局导航、短期防守推演，并另外测试三项同时关闭。策略网络、权重、温度和其他参数保持不变。所有文件都由独立的官方裁判进程运行。

第一组对手为没有参加训练的 Opus、Sol、GLM 和 Hydrogen，每个版本各打 2,400 局。下面的差值为完整版本减去对应的实验版本，正数表示启用该模块的得分更高。区间按 300 个地图与种子组合估算。

| 对照设置 | 首测得分率 | 同赛程复测 | 串行核对后 | 完整版优势及近似 95% 误差（百分点） |
| --- | ---: | ---: | ---: | ---: |
| 完整版 | 73.625% | 73.583% | 73.625% | — |
| 关闭瞄准修正 | 73.792% | 73.917% | 73.875% | −0.25 ± 1.85 |
| 关闭导航 | 72.667% | 72.667% | 72.583% | +1.04 ± 2.61 |
| 关闭防守 | 50.563% | 50.563% | 50.563% | +23.06 ± 2.46 |
| 关闭全部三项 | 51.417% | 51.500% | 51.500% | +22.12 ± 2.79 |

第二组由完整第 3 版直接对阵四个实验版本，使用另一批种子，每个对手各 1,200 局。这一表始终从完整版本的视角计分。

| 实验对手 | 首测得分率 | 同赛程复测 | 串行核对后的胜 / 平 / 负 | 核对后得分率 |
| --- | ---: | ---: | ---: | ---: |
| 关闭瞄准修正 | 47.58% | 47.67% | 565 / 14 / 621 | 47.67% |
| 关闭导航 | 50.38% | 50.29% | 599 / 9 / 592 | 50.29% |
| 关闭防守 | 55.54% | 55.71% | 660 / 13 / 527 | 55.54% |
| 关闭全部三项 | 52.33% | 52.50% | 622 / 12 / 566 | 52.33% |

两种测试都支持保留防守推演。瞄准和导航的总体收益在这批赛程中没有明显超过抽样误差。模块会相互影响，表内差值不能直接相加。

### 计时与复测

两组一共 16,800 局，使用相同编译产物在 WSL 内各运行两次。首轮直接执行项目目录下的程序，第二轮把程序复制到 Linux 临时目录。常规步始终使用 10 毫秒 CPU 上限。两轮分别有 18 局和 21 局至少一方发生故障，其中包括完整第 3 版自身超时的情况。不同的 CPU 负载可能影响提前停止推演的时机。

两轮中，44 局的回放摘要不同，26 局胜负结果不同。将回放差异和故障去重后，共需核对 46 局。每局单独运行 5 次，230 次均无故障，且每局 5 次的回放摘要完全相同。表中保留首测和复测两列，单独列出按以上核对结果替换这 46 局后的数字。上线表现以评测机实际逐局记录为准。

<details>
<summary>复现实验与串行核对</summary>

在仓库根目录运行。每个 `--tag` 对应一组保存在 `reports/` 下的 JSON 文件。执行此例会跑两轮共 33,600 局，另加按实际情况触发的核对对局。所用机器的计时抖动会影响需要核对的局数。

```bash
cd boomerang
python3 fetch.py --extended
python3 ablate.py --rounds 50 --workers 3 --seed 25123041 --tag abl
python3 ablate.py --rounds 50 --workers 3 --seed 25123041 --tag native --stage
opponents=(build/ablate_{focus,nav,guard,all}.cpp)
python3 evaluate.py player.cpp "${opponents[@]}" --rounds 100 --workers 2 \
    --seed 191208341 --tag v3abl
python3 evaluate.py player.cpp "${opponents[@]}" --rounds 100 --workers 2 \
    --seed 191208341 --tag nativev3 --stage
for name in full focus nav guard all; do
    src="build/ablate_$name.cpp"
    if [ "$name" = full ]; then src=player.cpp; fi
    python3 verify_runs.py "$src" o5 o6 o7 o8 \
        --runs "abl-$name" "native-$name" --out "checked-$name"
done
python3 verify_runs.py player.cpp "${opponents[@]}" \
    --runs v3abl nativev3 --out checked-v3
python3 compare.py checked-guard checked-full --foes o5 o6 o7 o8
```

</details>

## 石阵的出手机会

在第 3 版约 384 局时，选择与它在石阵和裂冰都完成过换边对局的对手。对每个对手版本，每张图只取最近的一组。按两组中较早的开局时间倒序，取最近的八个对手版本，核对了 32 局回放。石阵得到 6 / 16 分，裂冰得到 12 / 16 分。石阵十场失利中，有七场在出局前一帧手中没有回旋镖。这只是一个线索，失去持有状态也可能是处于劣势的结果。

为检验减少出手是否有帮助，在第 3 版上只调整 `shootBias`。这个参数加在投掷动作的网络分数上，负数代表减少主动出手。对手是第 3 版、第 2 版、关闭瞄准修正的第 3 版以及四个未参加训练的官方 AI。每个设置覆盖六张地图，每图 25 个种子、两个座位，共 2,100 局，其中石阵 350 局。

| 出手偏置 | 全图得分率 | 石阵得分率 | 石阵场均出手次数 |
| ---: | ---: | ---: | ---: |
| 0（参赛版本） | 67.05% | 67.29% | 1.117 |
| −1 | 67.26% | 68.71% | 1.066 |
| −2 | 66.81% | 68.00% | 1.003 |
| −3 | 66.60% | 65.86% | 0.983 |
| −5 | 66.98% | 63.57% | 0.863 |
| +1.5 | 66.93% | 67.43% | 1.163 |

初筛种子为 `12121650`。快速同进程测试中出现内存错误，该次测试未用于选取参数。上表采用独立裁判的 12,600 局。其中 21 局有一方报告故障。对任意一方报告故障或本方常规步 CPU 达到 4.5 毫秒的 50 局逐局串行复测，每局 5 次。复测均无故障，每局 5 次回放摘要都相同。按复测结果计分，有 7 局胜负发生变化。

初筛中得分最高的是 −1。按 25 个种子分组估计，石阵的提升为 1.43 ± 2.91 个百分点。使用另一批种子对这一设置做了独立复测。只在石阵上与上述七个对手各打 150 组换边对局，双方均未发生故障。完整第 3 版取得 1,400 胜、16 平、684 负，得分率 67.05%。偏置 −1 版本取得 1,391 胜、20 平、689 负，得分率 66.71%。差值为 −0.33 ± 1.09 个百分点。对达到 4.5 毫秒的两局各串行复测五次，得分不变。减少出手没有带来稳定提升，参赛时保留了偏置 0。

<details>
<summary>复现偏置实验</summary>

先按上面的模块实验生成 `build/ablate_focus.cpp` 并下载全部官方陪练。以下示例中，`--threshold-ms` 只用于事后筛选需要核对的记录，对局时仍然使用官方时限。

```bash
cd boomerang
git show 5b91c15:boomerang/player.cpp > build/v2.cpp
python3 - <<'PY'
from pathlib import Path
s = Path('player.cpp').read_text()
marker = 'float shootBias=0,'
assert s.count(marker) == 1
for i, bias in enumerate([0, -1, -2, -3, -5, 1.5]):
    code = s if not i else s.replace(marker, f'float shootBias={float(bias)}f,')
    Path(f'build/throw{i}.cpp').write_text(code)
PY
foes=(player.cpp build/v2.cpp build/ablate_focus.cpp o5 o6 o7 o8)
labels=(player v2 ablate_focus o5 o6 o7 o8)
for i in 0 1 2 3 4 5; do
    python3 evaluate.py "build/throw$i.cpp" "${foes[@]}" \
        --seed 12121650 --rounds 25 --workers 3 --tag "policy$i"
    python3 verify_runs.py "build/throw$i.cpp" "${foes[@]}" \
        --runs "policy$i" --out "checked-policy$i" --threshold-ms 4.5
done
for i in 0 1; do
    python3 evaluate.py "build/throw$i.cpp" "${foes[@]}" \
        --maps stonecircle --seed 19011703 --rounds 150 --workers 2 --stage --tag "stone$i"
    python3 verify_runs.py "build/throw$i.cpp" "${foes[@]}" \
        --runs "stone$i" --out "checked-stone$i" --threshold-ms 4.5
done
python3 compare.py checked-policy0 checked-policy1 --foes "${labels[@]}"
python3 compare.py checked-stone0 checked-stone1 --foes "${labels[@]}"
```

</details>

## 第 1 版与第 2 版的复测

使用官方 `dartfu-v3` 裁判，每版各 1,920 局。每次在一张地图上取同一种子，分别与四个官方 AI 各交换一次座位。共六张图，每图 40 个种子。得分率按胜 1、平 0.5、负 0 计算。

| 对手 | v1 胜 / 平 / 负 | v1 得分率 | v2 胜 / 平 / 负 | v2 得分率 | 提升（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Astra 团队终版 | 230 / 3 / 247 | 48.23% | 308 / 0 / 172 | 64.17% | +15.94 |
| Astra 海选版 | 236 / 2 / 242 | 49.38% | 325 / 0 / 155 | 67.71% | +18.33 |
| Carbon 团队终版 | 277 / 5 / 198 | 58.23% | 334 / 1 / 145 | 69.69% | +11.46 |
| Fable 海选版 | 326 / 4 / 150 | 68.33% | 333 / 11 / 136 | 70.52% | +2.19 |
| **合计** | **1,069 / 14 / 837** | **56.04%** | **1,300 / 12 / 608** | **68.02%** | **+11.98** |

按地图和种子分为 240 组，先在组内求两个版本的得分率差，再按组估计标准误。总提升的近似 95% 置信区间为 **+8.97 至 +14.98 个百分点**。结果只反映这一组固定对手。训练预测模型时使用过与官方 AI 的其他对局，天梯对手的风格分布会不同。

| 地图 | v1 得分率 | v2 得分率 | 提升（百分点） |
| --- | ---: | ---: | ---: |
| twinlakes | 60.78% | 76.09% | +15.31 |
| yinyang | 57.19% | 73.28% | +16.09 |
| stonecircle | 50.47% | 61.72% | +11.25 |
| skybridge | 52.66% | 68.91% | +16.25 |
| ruins | 42.34% | 52.34% | +10.00 |
| icefloes | 72.81% | 75.78% | +2.97 |

两版自身均无故障。v2 首步 CPU 最长 4.987 毫秒，后续最长 3.9 毫秒。v1 对手 Fable 在 `twinlakes` 种子 458999220 的一局有一次超时，表内保留原始平局。单独重跑三次均为 v1 负，按重跑结果计算，v1 总得分率为 56.02%。

### 复核前两版

在完整 Git 历史的仓库根目录执行。静态编译和本地对局无需账号。CPU 计时受机器负载影响。

```bash
cd boomerang
python3 fetch.py --official
mkdir -p build
git show 0ace40f:boomerang/player.cpp > build/v1.cpp
git show 5b91c15:boomerang/player.cpp > build/v2.cpp
python3 evaluate.py build/v1.cpp o1 o2 o3 o4 --rounds 40 --workers 3 --seed 12123511 --tag audited1
python3 evaluate.py build/v2.cpp o1 o2 o3 o4 --rounds 40 --workers 3 --seed 12123511 --tag audited2
python3 compare.py audited1 audited2
```

[评测脚本](boomerang/evaluate.py)将逐局记录保存在 `reports/` 下。[对比脚本](boomerang/compare.py)校验两次测试中对手、地图、种子和座位是否对应，避免拿不同赛程直接相减。
