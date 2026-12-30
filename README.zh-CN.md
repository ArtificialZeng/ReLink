# ReLink 复现指南

[English](README.md) · [跨机器人实验视频](https://raw.githubusercontent.com/ArtificialZeng/ReLink/main/media/bridge.mp4) · [成功和失败对照](https://raw.githubusercontent.com/ArtificialZeng/ReLink/main/media/replay.mp4) · [逐项成绩](results/by_task.csv)

![六项仿真回放](media/jobs.png)

这个项目把“任务该怎么做”和“命令会往哪里动”拆开验证。保留原有任务脚本，让程序观察位移，在线解出指令的变化，再用反变换修正下一个指令。控制路径不用神经网络、预训练特征、梯度下降或大模型。工程设计使用了 AI 辅助编程、开发期仿真、人工判断和任务先验。

**先读结果**。在同一套未知指令变换下，Fetch 每次沿三个方向各发一条小幅指令，提取 3×3 矩阵，Sawyer 复用这九个数。每套矩阵测 50 项已有技能，共 12 套。未经变换、打乱后不修正、错用下一套参数、使用测得参数、得知真实变换，五组成功次数分别为 596、22、49、591、592，每组共 600 轮。12 套都从校准中获益。额外将接收端方向偏转 5°、15°、30°、60°，复用旧参数分别成功 587、549、473、214 次。变换共享是人为设置的条件。真实关节损坏、延时和安全探测未验证。

**研究边界**。复用的是接口校准信息，任务能力来自原有的 50 个脚本。九个数只是变化部分，完整系统还包括逻辑、平台响应和已有技能。本项目使用仿真，未在实体设备上试验。平均步数不等于墙钟耗时。硬件不应直接执行这些试探动作。

## 如何运行

1. 解压后进入 ReLink 目录，在普通 Python 3.12 下运行 `python3.12 -B check.py`。无需联网或第三方包。这个检查会从原始行重算统计量、检查配对和本地哈希。它不会运行模拟器，也不代表第三方鉴定。
2. 按 README.md 创建三个隔离环境，运行 `bash build.sh` 生成 PushT 的本机动态库。只跑 Fetch 或 Sawyer 无需编译。依次运行单元测试和 spot.py 的三组复演。完整重跑命令、视频生成命令、数据含义和对标来源也见 README.md。
3. AI 项目可单独取用 relink.py 中的 Relink 类。用 identify(U,Y,t) 传入按列排列的动作与响应，用 step 更新本轮状态。各平台必须独立确定响应、延迟和动作范围。抓取示例见 hand.py，跨机器人静态补偿见 bridge.py 的 relay。没有通用的开箱即用真机适配器。
4. 控制程序不读取 results。测量与评估分别运行。跨平台评估器读取含真实矩阵的测量文件以施加扰动，仅在已知真值组给补偿函数真实矩阵。正常复用组只收到测量所得的矩阵。drift.py 使用同一组源测量。

## 结果索引

- results/summary.json 收录前 11,180 轮。公共 PushT 复测 500 轮加 1,000 轮，另有自定义扰动、抓取机制和传感器噪声实验。results/sawyer.csv 为各任务本机校准的成功次数，每项 10 轮。nominal 表示原始，broken 是换指令后不修正，relink 是换指令后修正，placebo 是正常指令也启用校准程序。
- results/calibration.jsonl 为 12 次源端测量。M 是估计矩阵，truth 是实验注入值，Y 是校正机械响应后的读数。共 36 条探测指令，不计为抓取任务。
- results/bridge.jsonl 和 panels.json 收录跨机器人的 3,000 轮。panels.csv 按变换分组，每行每种条件共 50 轮。by_task.csv 按任务分组，每行每种条件共 12 轮。shuffled 表示错用另一组参数，transfer 为正常传递，oracle 为直接告知真实变换。
- results/drift.jsonl 收录额外偏转的 2,400 轮。sensitivity.json 的零度列引用已有结果。全项目合计 16,580 轮计分仿真。相同起点的多种条件与多项任务共享的变换不独立，不能把总轮数当作独立样本数。
- plan.md、supplement.md、noise.md、blind.md、bridge.md、drift.md 记录各阶段的实验设计。主实验后新增的分析均为探索性检验，其中额外偏转复用同一批起点。本地哈希记录不构成公开预注册。media 为匹配原始记录后生成的仿真回放截图。
