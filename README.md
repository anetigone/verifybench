# VerifyBench 仿真样机

VerifyBench 检查机器人在一次释放后，能否根据画面决定继续、重试或再看一次。混合实验覆盖方块入盒后关盖、堆叠后加块、搭桥后加载。MuJoCo 模拟释放后的物理过程，动作由脚本执行。原始双任务样机和单任务配对实验的入口仍保留。

## 目录与运行方式

请在仓库根目录执行下文命令，`python` 指当前环境的解释器。共享场景、轨迹记录、验证器和策略在 [experiments/](experiments/)，回归测试在 [experiments/tests/](experiments/tests/)。研究笔记集中在 [notes/](notes/)。原有 `data/` 和 `results/` 路径保持不变。

| 实验 | 入口 | 说明 |
|---|---|---|
| Guardian 两帧推理 | `experiments.guardian.jobs`、`experiments.guardian.run` | [云端生成数据、环境配置、下载权重、推理与评分](experiments/guardian/README.md) |
| 三任务混合实验 | `experiments.mixed.generate`、`experiments.mixed.evaluate` | [数据划分、指标与理论界](notes/mixed_notes.md) |
| 三分支与多模型对照 | `experiments.panel.triples`、`experiments.panel.compare` | [七模型对照和版本差异](notes/panel_notes.md) |
| 早期样机与配对诊断 | `experiments.pilot.main`、`experiments.pilot.probe_pilot` | [单次补看的实验笔记](notes/probe_notes.md) |

## 服务器运行

所有实验共用一个 Conda 环境。按[服务器指南](experiments/guardian/README.md)开头的 Bash 命令指定环境路径和 pip 源，再在服务器上用 MuJoCo 生成数据。Git 忽略 `.env`、模型、`data/` 和 `results/`，笔记中指向本地实验产物的链接在新仓库中暂时不可用。

按指南安装 OSMesa 并激活环境后，可在 Linux 服务器上运行测试。

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
python -m unittest discover -s experiments/tests -v
```

测试会在临时目录生成样本，模型调用均为模拟请求。缺少渲染依赖或后端时会跳过仿真测试。

## 三任务混合实验

[实验笔记和理论界](notes/mixed_notes.md) 给出了样例、结果和完整推导。本地数据位于 `data/mixed_v1/`，对应[位置基线](results/mixed_positions/metrics.json)和[小规模 Qwen 回放](results/mixed_qwen/metrics.json)。首次运行时生成数据，已按 Guardian 指南生成过同一目录时跳过第一条。前两条命令均不使用 API，第三条在缓存缺失时会调用 OpenRouter 并产生费用。

```bash
python -m experiments.mixed.generate --out data/mixed_v1 --seed 41 --dev-pairs 4 --test-pairs 8
python -m experiments.mixed.evaluate --dataset data/mixed_v1 --out results/reproduce_positions
python -m experiments.mixed.evaluate --dataset data/mixed_v1 --pairs 1 --model qwen/qwen3-vl-8b-instruct --provider parasail --cache results/mixed_qwen_cache --out results/reproduce_qwen
```

`dev` 和 `test` 分别使用指定种子及下一个种子，每种任务都含低位释放、遮挡和高位释放三类样本。`stress` 复用测试集的低位释放正例，配上首帧、侧视相同但速度不同的失败分支。请分开报告两组结果，避免重复计入正例。复验使用 `--seed 51 --dev-pairs 4 --test-pairs 4`。所有输出目录除响应缓存外都需是新路径。

`--pairs` 按任务与条件各取指定数量的完整布局。省略时使用全部布局。`--budget` 约束开发集平均补看次数，默认为 2/3。阈值与策略按开发集零误放行和预算筛选，冻结后在测试集、速度反例上分别回放。也报告阈值 0.8 的各项固定对照。每次评测写出 `config.json`、`decisions.jsonl`、`metrics.json` 和配对核验 `paired.json`。

模型评测会预取初始、侧视、等待三种输入的响应，策略回放只读取自己选择的分支。缓存按模型、提供商、提示词版本、指令和有序图像内容区分。若调用中断，可用相同命令继续。每次独立抽样模型响应时使用新的缓存目录。

## 同一画面下的三种物理结果

[实验笔记](notes/panel_notes.md) 给出三分支构造、放行约束、首批和追加布局的结果。主对照见[七模型回放](results/panel_v2/comparison.json)，复现命令见下文的 OpenAI Platform 直连一节。第一条命令从上述测试集生成三分支样本，已有 `data/triples/` 时跳过。第二条命令需要五个 OpenRouter 模型的本地响应缓存，新服务器默认没有缓存。只跑 Guardian 时这两步都可跳过。

```bash
python -m experiments.panel.triples --source data/mixed_v1/test --out data/triples
python -m experiments.panel.compare --extended --out results/panel_repro
```

`experiments.panel.compare` 默认只读缓存。显式传入 `--online` 才请求缺少的响应，可能产生费用。默认五个 OpenRouter 模型仍为 `qwen8 qwen30 qwen235 mistral24 gemma27_ps`。直接使用 OpenAI Platform 的两个模型需显式选取。默认每个任务与条件各取两个布局，`--extended` 还对三分支实验的其余布局运行四图验证。三分支额外结果保存在各模型的 `triples.json` 中。

## OpenAI Platform 直连

在项目根目录的 `.env` 中设置 `OPENAI_API_KEY`，进程同名环境变量优先。官方请求使用 `https://api.openai.com/v1/chat/completions`，不使用 OpenRouter 的密钥或提供商配置。网络连接默认遵循进程的 `HTTPS_PROXY` 或 Windows 系统代理。如需仅为 OpenAI 指定 HTTP 代理，可在 `.env` 中另写 `OPENAI_PROXY=http://127.0.0.1:7897`，端口按本机情况修改。不要将 `.env` 上传到云端。

下面两条命令分别回放两个官方快照和全部七个模型。默认不访问网络。采集缺失的响应时，在相应的 `experiments.panel.compare` 命令末尾加 `--online`。若需复用原始缓存，请保持数据和图片编码不变。

```bash
python -m experiments.panel.compare --models oai41mini oai54mini --extended --out results/openai_replay
python -m experiments.panel.compare --models qwen8 qwen30 qwen235 mistral24 gemma27_ps oai41mini oai54mini --extended --out results/seven_replay
```

生成混合数据后，单次 API 试跑可以用 `python -m experiments.pilot.main evaluate --dataset data/mixed_v1/test --verifier openai --model gpt-5.4-mini-2026-03-17 --policies passive --limit 1 --out results/openai_smoke`。独立做混合评测时给 `experiments.mixed.evaluate` 指定 `--backend openai --model gpt-5.4-mini-2026-03-17 --cache results/model_cache/oai54mini` 和数据、输出目录。这两个入口会实际调用 API，混合评测只补齐未缓存的响应。

官方快照为 `gpt-4.1-mini-2025-04-14` 和 `gpt-5.4-mini-2026-03-17`。沿用相同的多图顺序、提示词和零温度，后者设置 `reasoning_effort=none`。官方响应只提供 token 用量，报告将 `cost_usd` 留空，按 [GPT-4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini) 和 [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) 的标准单价估算 `estimated_cost_usd`，与账户实际账单分开。

## Guardian 两帧验证

Guardian 原生输出布尔结论，分别评测动作前搭配释放后正视图、动作前搭配等待后正视图。没有侧视选择或置信度阈值。前一种可对照通用模型的被动验证，后一种比通用模型的三图等待少一帧。生成、推理和评分命令见 [Guardian 说明](experiments/guardian/README.md)。

## 生成 80 条配对轨迹

现有轨迹、图像和快照在 `data/`，对应评测输出在 `results/`，随机种子记在 `data/manifest.json`。以下命令使用新目录，以免与已有实验冲突。

```bash
python -m experiments.pilot.main prepare --out data/pilot_repro
python -m experiments.pilot.main evaluate --dataset data/pilot_repro --out results/pilot_repro
```

默认设置为两种任务，每种 20 个独立布局，每个布局在名义与扰动释放条件下各执行一次。新试验用 `--seed` 改变布局，使用新输出目录保存。正式划分应以 `layout_id` 为单位，同一布局下的两个分支留在同一集合。`--layouts-per-task 2` 可测试云端渲染和依赖。

## 调用模型

评测时优先读取环境变量 `OPENROUTER_API_KEY`，未设置时从项目根目录的 `.env` 读取同名键。提示词版本 `fields-v2` 只指定字段和取值范围，避免给出可直接照抄的分数。下面的命令先用两条轨迹检查图像输入和响应格式。删除 `--limit 2` 即评测整个数据集。

```bash
python -m experiments.pilot.main evaluate --dataset data/pilot_repro --out results/qwen --verifier openrouter --model qwen/qwen3-vl-8b-instruct --provider parasail --policies passive fixed_side fixed_wait task_fixed adaptive oracle --limit 2
```

模型列表可见不保证当前密钥能实际调用。正式运行记录模型、提供商、日期和原始响应。模型请求只包含指令、当前允许读取的 RGB 图像及其视角或时间。相同观测在每条 episode 内共享一次推理结果，`model_calls` 记录该策略独立执行时会调用几次。

## 配对补看诊断

[研究笔记](notes/probe_notes.md) 记录了原样机的单帧捷径、受控配对实验和一次补看的理论界。新实验单独生成堆叠任务，默认每种条件 10 个布局。每对初始图相同，标签相反。遮挡组靠侧视区分，滑动组靠等待区分。生成时逐对核验像素和物理结果，遇到不符合条件的布局会报错。以下命令在项目根目录运行，输出路径需尚未存在。

```bash
python -m experiments.pilot.main evaluate --dataset data/pilot_repro --out results/center_check --verifier center --policies passive
python -m experiments.pilot.probe_pilot --seed 29 --out data/pairs29
python -m experiments.pilot.main evaluate --dataset data/pairs29 --out results/pairs29 --verifier center --policies passive fixed_side fixed_wait preferred_probe side_or_retry adaptive
```

`center` 在最新图像上检查绿块中心的水平偏移是否小于 15 像素，绿块不可见则拒绝放行。初始图看不到绿块时推荐侧视，否则推荐等待。`preferred_probe` 始终执行推荐的补看，`side_or_retry` 只执行推荐的侧视，若推荐等待则直接重试。两种策略均需显式指定。它们也适用于 OpenRouter 验证器，便于和按置信度触发的 `adaptive` 对照。

## 协议与结果

- `prepare` 保存每条轨迹的动作后 MuJoCo 积分状态。初始观测包含动作前后图像。补看可切换到同一时刻的侧视图，或沿用正视图并让物理运行 0.7 秒。对每个分支，继续和重试的最终结果均由仿真产生。即时的相机切换与无补看分支共享物理状态。
- 放行条件来自物理谓词，并在参考静置轨迹的最后 100 ms 内重复核验。下游得分取决于各自分支的终态。重试直接把目标物体移到已知的名义释放位姿，关闭扰动并重新释放。它模拟一次理想重做，依然消耗模拟时间。侧视假设使用固定相机，仿真时间开销为零。
- 策略包括直接继续、总是重试、被动验证、固定侧视、固定等待、按任务固定、随机、按需补看和真值参照。按需策略用 `--threshold` 的上、下阈值触发补看，最多一次。默认阈值 0.8 用于验证流程。主实验应在独立开发集选择阈值。
- `metrics.json` 按策略和任务记录正确放行、误放行、总重试和已就绪时重试的次数，并报告最终成功率、补看次数、模拟耗时和模型调用次数。放行风险的分母为所有已放行样本，误放行率的分母为所有物理上未就绪的样本。`decisions.jsonl` 保留逐条决策和 API 元数据。

在 `seed=27` 的 80 条预实验中，理想重试饱和了最终成功率。检验诊断收益时，先比较误放行次数，再比较同等误放行下的正确放行、重试和耗时。这里的模拟耗时包含等待和重做，API 调用耗时需要另测。

原样机的布局扰动用于验证流程。混合实验和三分支实验已加入独立布局及配对反例。当前理论界依赖所构造的观测相等关系，尚未给出对未知场景分布的统计保证。
