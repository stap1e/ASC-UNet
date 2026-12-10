# ASC-U-Net Research Overlay / 第一轮机制实验代码包

基于 `stap1e/ASC-UNet` 的 `main` 提交 `34620124048ea895c1b7f5a8a7a787752829b9fa` 接口制作。
这是 **增量代码包**，不是完整仓库，也不覆盖原有 `methods/asc_unet.py` 或 M0–M7。请将压缩包内目录结构合并进 ASC-UNet 根目录。所有源码均为新增文件；原项目的模型、配置和 Stage A/B/C 训练仍可原样使用。

## 一、修改 / 新增说明

| 新增文件 | 内容 |
|---|---|
| `models/asc_unet/research_context.py` | 物理位置条件化 Local-to-Context Cross-Attention；Stage 3+4 多尺度 token；无效 token 屏蔽；中心 ROI 不变的 masked / block shuffle / voxel shuffle；中心裁剪 |
| `experiments/asc_unet/research_core.py` | 统一原始 ASC 模型适配、单分支大 Patch、固定上下文、低分辨率 Preview、HDF5 成对裁剪、指标、checkpoint 初始化 |
| `methods/train_asc_research.py` | 全监督匹配预算训练：Local / Large-center / Large-full / ASC / Cross / Cross-multi / Preview，可用原模型 checkpoint 初始化或冻结 backbone |
| `methods/evaluate_asc_research.py` | 独立 eval-only；按病例、策略流式 CPU 累加滑窗预测；相同滑窗和 Dice 定义；单候选预算路由；逐 ROI 增益输出；原 M7 不再需要启动训练 |
| `experiments/asc_unet/online_toy.py` | 在线合成数据，远端线索必在真实候选 Context 中；局部自足和歧义样本；反事实成对数据 |
| `methods/train_asc_toy.py` | 合成任务训练及独立反事实测试 |
| `experiments/asc_unet/compare_runs.py` | 配对患者 bootstrap、效果差异、区间统计 |
| `tests/test_asc_research_overlay.py` | 独立 CPU 单测：中心不变、干预有效、注意力梯度、全无效 context、反事实线索覆盖 |

## 二、实验优先级及执行示例

以下命令均从仓库根目录执行；使用已安装 CUDA PyTorch 的环境。例中 `DATA` 必须指向实际 HDF5 数据根目录，包含 `train_l.txt`、`val.txt`、`labeled_h5/`。配置默认 FLARE20（20 个标注病例，不使用未标注数据）。先确认当前 GPU 实际可用，示例 `CUDA_VISIBLE_DEVICES=3` 仅是你此前报告的卡号。每个 `--out` 必须是未存在的新目录。`--checkpoint` 加载旧 ASC 或新研究 runner checkpoint 的 encoder/decoder 用作继续训练初始化，不是 optimizer resume；`--init_unet` 使用已有原始 U-Net 权重。两者不要同时传。评估则严格加载完整模型权重。

### P0：校准基线与训练预算

```bash
export DATA=/path/to/FLARE22-320
export M0=configs/asc_unet/M0_original_unet.yaml
export M3=configs/asc_unet/M3_gated_context.yaml
CUDA_VISIBLE_DEVICES=3 python methods/train_asc_research.py --base_dir "$DATA" --variant "$M0" --architecture local --out runs/research/m0_lr001 --steps 3000 --lr 0.001 --batch 1 --accumulate 4 --amp
```

在同一固定患者划分下比较 AdamW lr=0.1/0.01/0.001，以及项目原优化器的学习率设置（若为 SGD 可用 `--optimizer sgd`，原始配置仍需核实）。将选定配置长跑 37500 步并保存中间 checkpoint；不要用不同学习率 schedule 的中间点冒充独立短跑。

独立评估：

```bash
CUDA_VISIBLE_DEVICES=3 python methods/evaluate_asc_research.py --base_dir "$DATA" --checkpoint runs/research/m0_lr001/step_3000.pth --policies local large --context_shape 96 192 192 --out runs/research/eval_m0
```

`large` 即同一权重直接扩大推理 FOV、最终只评估相同中心 ROI。两种推理使用完全一致的中心窗口网格。

### P1：上下文价值与公平控制（最重要）

从同一个基线 checkpoint 开始（以下例用 6250 步权重；先实际生成）。所有变体使用相同 `--steps 6250 --batch 1 --accumulate 4 --seed 2026 --lr <已校准值>`，以下 bash 示例将学习率置为初始候选 0.001，并非验证过的最佳值：

```bash
export INIT=runs/research/m0_long/step_6250.pth
export LR=0.001
# 匹配局部训练、大 Patch 两种监督口径
for ARCH in local large_center large_full; do
  CUDA_VISIBLE_DEVICES=4 python methods/train_asc_research.py --base_dir "$DATA" --variant "$M0" --architecture "$ARCH" --checkpoint "$INIT" --steps 6250 --lr "$LR" --batch 1 --accumulate 4 --amp --out "runs/research/$ARCH"
done
# M3 和信息控制：相同形状、参数、分割目标，改变外围信息
for MODE in true masked shuffle; do
  CUDA_VISIBLE_DEVICES=4 python methods/train_asc_research.py --base_dir "$DATA" --variant "$M3" --architecture asc --checkpoint "$INIT" --intervention "$MODE" --steps 6250 --lr "$LR" --batch 1 --accumulate 4 --amp --out "runs/research/asc_$MODE"
done
```

`masked` 是相同大 Tensor 的无额外真实信息控制；`shuffle` 保留完全有效外围块的值集合和块内部结构、破坏块间关系，不是严格因果证明。`voxel_shuffle` 是更强扰动，容易产生 OOD。不能用 GT 参与模型选择。

```bash
CUDA_VISIBLE_DEVICES=4 python methods/evaluate_asc_research.py --base_dir "$DATA" --checkpoint runs/research/asc_true/step_6250.pth --policies local fixed masked shuffle --export_gains --out runs/research/eval_asc_true
```

对同一个 checkpoint 的 `local` 和 `fixed` 结果做差，即推理信息收益；与匹配继续训练的 M0 对照做差，即训练表征收益。比较 `large_center` 与 ASC 固定上下文，判断复杂双路径是否必要。`large_full` 额外使用外围标签，应单列为强基线而非纯输入控制。

配对比较示例（先产生对应 eval 目录）：

```bash
python experiments/asc_unet/compare_runs.py --a runs/research/eval_m0_continued/cases.json --b runs/research/eval_asc_true/cases.json --policy_a local --policy_b fixed --out runs/research/paired.json
```

### P2：远端语义传递 / 在线合成任务

```bash
for ARCH in local large asc cross cross_multi preview; do
  CUDA_VISIBLE_DEVICES=7 python methods/train_asc_toy.py --architecture "$ARCH" --device cuda:0 --steps 1500 --seed 2026 --out "runs/research/toy_$ARCH"
done
# 原 M4/M4b 对照：
CUDA_VISIBLE_DEVICES=7 python methods/train_asc_toy.py --architecture asc --semantic_mode global_attention --out runs/research/toy_self_attention
CUDA_VISIBLE_DEVICES=7 python methods/train_asc_toy.py --architecture asc --semantic_mode large_kernel --out runs/research/toy_cnn
```

先跑 5–10 步确认环境；正式合成实验建议 5 个独立种子。距离、半径和 Context 大小可调，若 marker 不能完整放入 Context 会直接报错，而不是把不可观察样本误当成学习失败。对 `ambiguous` 看真实及反事实准确率、中心预测翻转率；对 `clear` 看外围标记被反转时预测是否稳定。合成任务只用于机制判断，不用来证明医学数据优势。

### P3：在真实 FLARE20 上比较新语义模块

```bash
for ARCH in cross cross_multi preview; do
  CUDA_VISIBLE_DEVICES=4 python methods/train_asc_research.py --base_dir "$DATA" --variant "$M3" --architecture "$ARCH" --checkpoint "$INIT" --steps 6250 --lr "$LR" --batch 1 --accumulate 4 --amp --out "runs/research/$ARCH"
done
```

`cross` 仅用 Stage 4，`cross_multi` 查询 Stage 3+4，`preview` 对同一 Context 进行 2×/轴 masked average pooling，随后共享 Encoder 提取语义特征（`--preview_factor 2`）。后续应单独验证 4× 和整图一次编码缓存，本包未实现整图缓存。Cross/Preview 与原 ASC 的模型参数量、计算图不同，必须报告参数/实测效率；不要把注意力增加容量的收益直接当成语义机制证明。

### P4：独立路由验证（仅在固定上下文有价值时）

本评估器每次使用 **一个指定候选 Context**，允许精确匹配每个病例的 context invocation count。可分别运行三个候选 FOV。`--budgets` 是 [0,1] 内的调用比例上限向下取整；为公平比较，同预算的随机、熵、学习、GT Oracle 都选择相同数量，哪怕有负收益。Oracle 最大化可加的 ROI Gain（CE 或类别平衡 CE），不是 Volume Dice 上界。

```bash
CUDA_VISIBLE_DEVICES=4 python methods/evaluate_asc_research.py --base_dir "$DATA" --checkpoint /path/to/stageB_final.pth --context_shape 96 192 192 --policies local fixed random entropy oracle --budgets .25 .5 .75 1 --export_gains --out runs/research/oracle
```

若确实已有训练好的 Stage-C Gain checkpoint，可额外加入 `learned`；Stage B 中存在 gain head 不代表它已经训练。学习收益目标须和 checkpoint 的 `gain_target_weighting` 一致。`--case_ids` 可指向正式的独立验证 / 测试清单。训练、校准、最终测试须患者级分离；不能把已参加 backbone 训练的患者称为真正的 gain holdout。当前 replay 先离线扫描再按策略重放；时间是 replay 运行时间，**不等于部署端推理延迟**。需要测真实 lazy routing 延迟时仍应使用原 `predict_adaptive()` 并单独 profile，不得将 oracle/scan 开销伪装成线上速度。

### P5：FixMatch 强基线（可选，仍是有监督微调）

用 `--init_unet /path/to/fixmatch_checkpoint.pth` 分别训练 local/large_center/asc/cross。增加 `--freeze_backbone` 可验证只训练额外上下文模块的收益；先确认 checkpoint 的类别、归一化、相同输入 logits 和数据分割完全一致。本包不引入 unlabeled 数据或伪标签，不实现真正的 ASC-FixMatch。

## 三、判定规则

1. M0 收敛性、统一预测 Dice 和训练协议先确认。若 M0 不可信，暂停性能归因。
2. 同一 checkpoint 固定 Context 相对 Local 应存在真实推理收益（或可靠的困难器官收益）。真实 vs masked/shuffle 的差异需结合 OOD 与扰动覆盖率解释。
3. 若 ASC 不优于 Large-center 的准确率/效率，不强行保留双路径。若 ASC Local 优于匹配 M0，优先研究训练时多上下文表示学习。
4. Oracle 在匹配预算下若无明显优势，停止 M6 大规模扫描。若有优势才继续 Stage C 和预览条件路由。
5. 初筛单 seed；主要结论使用至少 3 个训练 seed，并报告患者配对结果。不能把重复滑窗当作独立样本。

## 四、当前限制和验证状态

- 本包基于指定 GitHub 提交的源码接口静态实现，当前容器无法克隆该仓库（DNS 无法解析 GitHub），所以未在真实完整仓库中运行集成测试；**未执行 FLARE20 或 GPU 训练**。独立模块 CPU pytest：3 项通过；全部 Python 文件已通过语法编译。请先在目标仓库做 `--steps 2` / `--max_cases 1` 的集成冒烟。
- 使用新研究 runner 统一损失为 `(w_local*L_local+w_ctx*L_ctx)/(w_local+w_ctx)`；原 Stage B 默认加和，两者梯度尺度不同。不能把原 Stage B 数字直接混入新 runner 对照。`--steps` 指计划 optimizer updates，AMP 溢出可能跳过实际更新。采用固定 ROI 采样轨迹、batch 1/累积 4，不能声称等价于原 batch 4 尤其是 BatchNorm。当前训练没有 resume 和在线 val；通过保存 checkpoint 后 eval-only 评价。
- 当前固定预处理 spacing 与同一 D/H/W 网格，不支持一般 affine、原始患者变 spacing。Cross 的 Preview 是固定局部候选低分辨率版本，不是整图原生分辨率学习。低分辨率小图可能不满足 InstanceNorm 最小瓶颈空间需求。
- 评估器使用 CPU 全病例累加器，一次仅保留一个策略。可显著减少历史 GPU probability list 占用，但仍需 CPU RAM；不存在完整 GPU latency/memory benchmark。滑窗覆盖规则复用原 `window_origins`，从原始图像坐标裁剪，避免将预填充当成有效解剖信息。`cases.json` 输出 Legacy Dice、present-class Dice、absent-class FP 和逐类交并集，`windows.csv` 输出 gain、前景/边界/背景收益及错误修复/引入统计。HD95、NSD、逐层 linear probe、梯度投影干预、患者级交叉拟合 Gain、真正多候选全局预算背包优化、端到端自适应 Preview 尚未实现；应在 P0–P3 获得真实机制收益后扩展。
- 原仓库 M7 空 summary、Stage C 原有评价路径和硬编码 source commit 未被直接修改；新增入口绕过 M7 无训练路径并显式对齐 gain weighting。请保留原始 commit 及本 overlay 的版本记录。所有命令是建议实验设置，没有伪造实验数据。
