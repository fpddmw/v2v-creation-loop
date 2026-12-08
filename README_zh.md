<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <img src="docs/media/logo.svg" alt="Recreate-AAA" width="132">
  </picture>
</p>

<h1 align="center">Recreate-AAA</h1>

<p align="center">
  <b>用你自己的编码 agent，把一段游戏视频变成能玩的浏览器游戏。</b>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>中文</b>
</p>

<p align="center">
  <a href="#安装"><b>安装</b></a> ·
  <a href="#作品展示">作品展示</a> ·
  <a href="#为什么是-recreateaaa">为什么是 Recreate-AAA</a> ·
  <a href="#recording-2-game">Recording 2 Game</a> ·
  <a href="#使用">使用</a> ·
  <a href="#引用">引用</a> ·
  <a href="https://recreate-aaa.github.io/">网站</a> ·
  <a href="https://recreate-aaa.github.io/games/elden/">▶ 试玩艾尔登法环</a>
</p>

<p align="center">
  <a href="docs/media/recreateaaa-promo.mp4"><img src="docs/media/promo.gif" alt="原作与复刻版并排，用同一份手柄输入回放：艾尔登法环、GTA VI、尼尔：机械纪元、刺客信条：奥德赛" width="820"></a>
  <br>
  <sub>左边是原作，右边是复刻版，由同一份手柄输入驱动。点击观看带声音的完整宣传片。</sub>
</p>

## 从创意生成可玩的游戏

`recreate create` 接收文字创意，用 OpenAI Images 提供第一张想象画面，用 Matrix-Game 2.0 Universal 生成动作条件视频。每段视频和动作被注册为原生 Recreate-AAA 视频任务和 GameGym 记录。原生分析、契约交接和构建工作区负责落地，原生 `replay_compare`、`look_fit` 与 `controls_check` 提供施工反馈。真实回放通过后，下一轮使用游戏边界的截图、俯视图和相机状态。

本机先用 `recreate doctor` 检查 FFmpeg、FFprobe、Node/npm 和 Chromium。在环境里配置 `OPENAI_API_KEY` 和 Codex CLI 登录。Matrix-Game 使用官方 CUDA 环境和 Universal 权重。设置 `MATRIX_GAME_DIR`、`MATRIX_GAME_CHECKPOINT`、`MATRIX_GAME_VAE_DIR`，分别指向上游 `Matrix-Game-2`、Universal checkpoint 和 Wan VAE 目录。SSH 推理使用 `MATRIX_GAME_SSH` 与远端绝对路径，`MATRIX_GAME_PYTHON` 可指定远端解释器。

```sh
uv run python -m recreate create run --idea-file idea.md --rounds 3 --run-dir work/creation/demo
uv run python -m recreate create status --run-dir work/creation/demo
uv run python -m recreate create run --resume --run-dir work/creation/demo
```

`--rounds 3` 包括首轮创建和两轮扩建。可以单独调用 `init`、`explore`、`imagine`、`analyze`、`build`、`verify` 和 `deliver`。[逐步执行](skills/idea-to-game/SKILL.md)

自动构建时，Codex 通过当前轮次的本地工具服务调用原生浏览器工具。构建者在自己的候选目录写代码，Harness 在宿主运行回放并把结果和对照图路径返回给构建者。

`world_design.json` 累积各轮已接受的契约和场景边界。轮次目录保存目标视频、GameGym 任务名称、回放报告、候选源码位置和实际边界观测。合成视频的画面与控制分数用于构建反馈，交付报告以运行、契约、回放产物和实际接缝验证为门禁。用 `--fixture-video /path/to/clip.mp4` 可联调原生环节，运行状态会标注 fixture。

## 安装

把这句话发给你的编码 agent（Claude Code、Codex、Cursor、Gemini CLI……）：

```text
Install Recreate-AAA by following https://raw.githubusercontent.com/Recreate-AAA/Recreate-AAA/main/INSTALL.md
```

然后在任何文件夹里说：`把这段游戏视频复刻成一个游戏：<链接>`。用 Claude Code 或 Codex 的话，先在
Recreate-AAA 文件夹里把 `CLAUDE.md` 作为系统提示词启动：

```sh
claude --system-prompt-file ".\CLAUDE.md"                        # Claude Code
codex -c model_instructions_file="$HOME/Recreate-AAA/CLAUDE.md"   # Codex
```

<sub>agent 会检查机器，把 Recreate-AAA 克隆到 `~/Recreate-AAA`，运行 setup，并为这台机器上的每个编码 agent 装好
`recording-to-game` skill。</sub>

## 作品展示

[recreate-aaa.github.io](https://recreate-aaa.github.io/)。

| 游戏 | 原作 | 复刻版 |
|:--|:-:|:-:|
| **艾尔登法环**<br><sub>DLC 最终 Boss 拉塔恩。</sub><br>[▶ 试玩](https://recreate-aaa.github.io/games/elden/) | <img src="https://recreate-aaa.github.io/media/figures/elden-original.webp" alt="艾尔登法环原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/elden-recreation.webp" alt="艾尔登法环复刻版" width="300"> |
| **GTA VI**<br><sub>警车紧追的逃亡枪战。</sub> | <img src="https://recreate-aaa.github.io/media/figures/gta-original.webp" alt="GTA VI 原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/gta-recreation.webp" alt="GTA VI 复刻版" width="300"> |
| **尼尔：机械纪元**<br><sub>2B 与 9S 在游乐园迎战巨型坦克。</sub><br>[▶ 试玩](https://recreate-aaa.github.io/games/nier/) | <img src="https://recreate-aaa.github.io/media/figures/nier-original.webp" alt="尼尔：机械纪元原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/nier-recreation.webp" alt="尼尔：机械纪元复刻版" width="300"> |
| **刺客信条：奥德赛**<br><sub>先借老鹰伊卡洛斯侦察，再徒步攀爬。</sub> | <img src="https://recreate-aaa.github.io/media/figures/odyssey-original.webp" alt="刺客信条：奥德赛原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/odyssey-recreation.webp" alt="刺客信条：奥德赛复刻版" width="300"> |
| **黑神话：悟空**<br><sub>冰面上与亢金龙的一战。</sub><br>[▶ 试玩](https://recreate-aaa.github.io/games/wukong/) | <img src="https://recreate-aaa.github.io/media/figures/wukong-original.webp" alt="黑神话：悟空原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/wukong-recreation.webp" alt="黑神话：悟空复刻版" width="300"> |
| **只狼**<br><sub>从荒废寺庙一路跑进阿什纳城外。</sub> | <img src="https://recreate-aaa.github.io/media/figures/sekiro-original.webp" alt="只狼原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/sekiro-recreation.webp" alt="只狼复刻版" width="300"> |
| **街头霸王 6**<br><sub>同样的按键，同样的波动拳。</sub> | <img src="https://recreate-aaa.github.io/media/figures/hero-sf6-original.webp" alt="街头霸王 6 原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/hero-sf6-recreation.webp" alt="街头霸王 6 复刻版" width="300"> |
| **赛博朋克 2077**<br><sub>同样的输入，持续 6 分钟。</sub> | <img src="https://recreate-aaa.github.io/media/figures/cyberpunk-original.webp" alt="赛博朋克 2077 原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/cyberpunk-recreation.webp" alt="赛博朋克 2077 复刻版" width="300"> |
| **蔚蓝**<br><sub>第 1 章，2 小时 21 分钟重建完成。</sub> | <img src="https://recreate-aaa.github.io/media/figures/hero-celeste-original.webp" alt="蔚蓝原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/hero-celeste-recreation.webp" alt="蔚蓝复刻版" width="300"> |
| **植物大战僵尸**<br><sub>泳池 3-7 关：同样的种植，同样的时刻。</sub> | <img src="https://recreate-aaa.github.io/media/figures/pvz-original.webp" alt="植物大战僵尸原作" width="300"> | <img src="https://recreate-aaa.github.io/media/figures/pvz-recreation.webp" alt="植物大战僵尸复刻版" width="300"> |

## 为什么是 Recreate-AAA

| | 世界模型<br><sub>Genie 3、Matrix-Game</sub> | Prompt 生成游戏的 agent<br><sub>OpenGame、一句话生成</sub> | **Recreate-AAA** |
|:--|:-:|:-:|:-:|
| 复刻你给它看的那个游戏 | — | — | ✅ |
| 3A 级画面 | ✅ | — | ✅ |
| 真正的游戏：能留下来的代码、规则和状态 | — | ✅ | ✅ |
| 由原作自己的手柄输入驱动 | — | — | ✅ |
| 和原作并排回放，一轮一轮直到对上 | — | — | ✅ |
| 浏览器标签页里直接运行，不需要 GPU 服务器 | — | ✅ | ✅ |
| 开源 | 部分 | ✅ | ✅ |

世界模型生成的是画面，prompt 生成的是想象。Recreate-AAA 复刻你给它看的那个游戏，并用原作自己的输入回放来证明。
**同样的输入，同样的游戏。**

## Recording 2 Game

Recreate-AAA 的方法：一段游戏录像进去，出来一个回放起来和它一样的游戏。

<p align="center">
  <img src="docs/media/workflow.gif" alt="工作流程：原作的视频和输入交给 Video Agent 和控制器；Agent Build 修改游戏；Replay 用同一份输入运行它；Compare 和原作对照，把修改清单发回去，直到通过、产出游戏" width="820">
</p>

1. **原作。** 素材，以及有的话一并录下的输入。
2. **Video Agent。** 写合同：抽帧、查 Wiki。
3. **Agent Build。** 修改游戏：规则探测、Tripo 资产、重建场景、调色。
4. **Replay。** 用和素材相同的输入运行游戏。
5. **Compare。** 和原作对照；没对上的作为修改清单发回给 Agent Build。
6. **游戏产物。** 通过之后：一个能玩的网页游戏。

每一步都由你自己的编码 agent 用 pipeline 的说明和工具完成，不会另起别的 agent。基于物理的渲染套件默认开启；
Wiki 资料研究、Tripo 3D 模型、用高斯泼溅重建场景是可选项。高斯泼溅重建很吃显卡：训练需要一块 NVIDIA（CUDA）
显卡，本机或通过 SSH 连到的另一台机器都可以。推荐 24 GB 显存（RTX 3090、4090、5090），720p 下
三分钟以内的片段都够用；16 GB（RTX 4080、5080）适合一分钟左右的片段。回放和游玩重建出来的场景也需要显卡。

## 使用

在任何文件夹里，告诉你的编码 agent 你想要什么，比如 `把这段游戏视频复刻成一个游戏：<链接>`。接下来交给
`recording-to-game` skill。它的 setup 会问你要哪一段、有没有原始输入、开哪些选项（目标不用你定：默认就是把这一段复刻成和原游戏一样），并把每个回答写进仓库根目录的
同一个文件 `recreate.toml`；agent 会先把这个文件的内容告诉你，你点头之后才开始。然后你的 agent 写合同、做游戏，交付 `work/NAME/delivery/`：游戏本身、检查报告，
以及游戏和原片并排的截图。

<details>
<summary>命令、设置和 skill</summary>

这个文件你也可以自己填：填好了，问题就都答完了；同一个文件还能把同一个复刻重新准备一遍。命令负责准备、提供 pipeline
的工具和做检查，没有一条会启动 agent：

```sh
uv run python -m recreate doctor            # 这台机器能做什么
uv run python -m recreate init demo         # 根目录的 recreate.toml：所有问题，未回答的是 "?"
uv run python -m recreate check             # 当前配置、哪些还没回答、这台机器还缺什么
uv run python -m recreate confirm demo      # 你对这个文件点头；analyze 和 build 只在这之后才开始
uv run python -m recreate prepare demo      # 截取那一段，抽参考帧
uv run python -m recreate analyze demo      # 准备分析：work/demo/ANALYZE.md 说明怎么写合同
uv run python -m recreate tool demo         # pipeline 的工具做成的命令：素材、进度、回放、Tripo
uv run python -m recreate handoff demo      # 合同的完成检查
uv run python -m recreate build demo        # 准备构建：work/demo/BUILD.md 说明怎么做游戏
uv run python -m recreate status demo       # 合同还欠什么，或者构建做到哪了
uv run python -m recreate deliver demo      # 检查，然后生成 work/demo/delivery/
```

```toml
[footage]
source = "https://www.youtube.com/watch?v=..."
start = 10
end = 70
inputs = ""            # 有原始输入时，填录像文件夹

[options]
wiki = true            # 把游戏有文档记载的规则、数值和地图写进合同
game_name = "..."
tripo = true           # 给角色、武器、载具和道具做 3D 模型
```

不选任何选项时，就是基准 pipeline 的默认跑法：它的合同、构建说明、工具和检查都不变，只是在基准会另起一个 agent 的地方，
换成你的 agent；另外加上几样不花额外成本、只有好处的功能。下面这些都默认开启，不用选：

| 功能 | 作用 |
|---|---|
| Video Agent 的部分 | 你的 agent 用 pipeline 的素材工具研究画面，写出合同：GAMEPLAY.md 等说明文档，以及 game_design.json；由 pipeline 自己的检查判断合同是否完成 |
| Agent Build | 你的 agent 在 pipeline 准备好的工作区里，按它的构建说明、用它的工具做游戏，直到检查过的要求达到目标，默认 100%（文件里的 `target`） |
| 和原片回放对照（`replay_tools`） | builder 用素材的输入回放自己的游戏，并和原片并排：有录下的输入就用录下的；没有时用 Video Agent 从画面里读出的输入；影片类素材（预告片、剪辑过的视频）用一段空输入 |
| 对齐回放（`align_videos`） | 这些回放的开始和运行方式和评测一致 |
| 显卡回放（`search_gpu`） | 有显卡时，回放用显卡绘制 |
| 渲染套件（`render_kit`） | 给 builder 的物理渲染、PBR 材质库和对照原片自动调画面（`build --no-render-kit` 可以关掉） |

| Skill | 内容 |
|---|---|
| `recording-to-game` | 唯一的入口，也是 setup 唯一安装的 skill：和用户一起完成 setup 并写入 `recreate.toml`，从视频或录像到检查通过的游戏的各个阶段，作为背景的整个流程和功能说明，以及高斯泼溅重建的详细内容 |
| `video-to-game-understanding` | 怎么写合同：`recreate analyze` 通过 `ANALYZE.md` 交给你的 agent |
| `builder-progress`、`tripo3d` | 构建的进度工具，以及开了该选项时的 Tripo 模型：`recreate build` 把它们放进构建的工作区 |

</details>

## 引用

如果你的工作用到了 Recreate-AAA，请引用本仓库：

Weijia Zhang\*, Runkun Chen\*, Wayne Chi\*, Tianyi Zhang, Zeyi Liu, Tianyi Ma, Yinting Chen, Shuheng Cao, Haozhe Wang,
Kunlun Zhu, Hongyi Du, Ruiqi Chen, Seth Karten, Junbo Zou, Xuan Zhang, Weihao Xuan, Yunze Xiao, Juanxi Tian

<sub>\* 共同负责人（co-lead）</sub>

```bibtex
@misc{zhang2026recreateaaa,
  author       = {Zhang, Weijia and Chen, Runkun and Chi, Wayne and Zhang, Tianyi and Liu, Zeyi and
                  Ma, Tianyi and Chen, Yinting and Cao, Shuheng and Wang, Haozhe and Zhu, Kunlun and
                  Du, Hongyi and Chen, Ruiqi and Karten, Seth and Zou, Junbo and Zhang, Xuan and
                  Xuan, Weihao and Xiao, Yunze and Tian, Juanxi},
  title        = {{Recreate-AAA}: Turn a Gameplay Video into a Playable Browser Game},
  year         = {2026},
  howpublished = {\url{https://github.com/Recreate-AAA/Recreate-AAA}},
  note         = {Version 0.1.0}
}
```

GitHub 页面上的 “Cite this repository” 按钮读取的是 [`CITATION.cff`](CITATION.cff) 里的同一条目。

## 许可证

[Apache-2.0](LICENSE)。`vendor/three` 是 three.js（MIT）。展示中的游戏和素材归各自的权利人所有。

## 声明

- Recreate-AAA 是非商业的研究项目。所有数据集都来自开源数据集或网络视频。所有游戏和画面归各自所有者所有。
- 只开源智能体工作流 / 技能。我们不开源、也不主张任何人的游戏 IP。
- 没有任何反编译。没有使用任何原版游戏文件、源代码或提取的资源。智能体只通过观察视频画面，从零编写 Three.js。
