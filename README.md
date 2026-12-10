# ASC-U-Net 独立版

源自 SemiGen 的 research/u-gain-study 分支，提交 9832190。这里包含 ASC-U-Net 模型、M0–M7 配置、合成示例和真实 HDF5 数据的分阶段训练入口。模型和实验配置来自该提交。桌面版将数据路径、日志、设备选择和本地滑窗验证改为独立实现。

## 运行 CPU 示例

```powershell
Set-Location (Join-Path ([Environment]::GetFolderPath('Desktop')) asc_unet)
python scripts/asc_unet_example.py --device cpu --threads 2
```

这条命令会执行本地分割前向和反向、上下文融合与自适应推理。也可以在合成数据上短跑 A/B/C 训练。

```powershell
python scripts/asc_unet_example.py --device cpu --threads 2 --train --steps_a 2 --steps_b 2 --steps_c 2 --eval_every 2 --train_volumes 8 --gain_volumes 8 --test_volumes 8 --out synthetic_report.json
```

在其他机器上，先用 Python 3.10 或更新版本执行 `python -m pip install -r requirements.txt`。CUDA 训练需要 CUDA 版 PyTorch。

## 训练真实 HDF5 数据

`--base_dir` 指向如下目录。清单每行一个不带扩展名的病例 ID。HDF5 的 `image` 和 `label` 数据集均为 `[D, H, W]`，标签为整数类别索引。

```text
dataset/
  train_l.txt
  val.txt
  labeled_h5/
    case_id.h5
```

FLARE20 的 M6 训练示例。默认输出到当前项目下的 `runs/`，内有阶段 checkpoint、验证 JSON 和训练日志。

```powershell
python methods/asc_unet.py --cli_dataset FLARE20 --base_dir 'D:\data\FLARE22-320' --variant M6_gain_routed --device cuda:0 --local_shape 64 128 128 --context_shapes 80 160 160 96 192 192 112 224 224 --stages A:25,B:25,C:5 --val_window_batch 1 --exp flare20_m6
```

- 可用数据预设为 `FLARE20`、`FLARE40`、`AMOS80` 和 `AMOS120`。用 `--config` 指定自己的数据 YAML，至少包含 `nclass`、`batch_size`、`lr` 和 `val_patch_size`。可用 `spacing` 和 `labelnum` 指定间距及标注数量。
- `--variant` 接受 `configs/asc_unet/` 内的配置名或自己的 YAML 路径。M0/M1 仅运行 A，M2–M5 和 M4b 运行 A/B，M6 可运行 A/B/C 或追加 D。M7 使用 `--init_from` 载入分割权重做 oracle 分析。
- 大规模实验前可先用 `--stages A:1,B:1,C:1 --max_iters_per_epoch 1 --max_val_cases 1 --resume 0` 做链路检查。完整数据体积的 CPU 训练会明显慢于 GPU。
- 用 `--help` 查看全部选项。桌面目录不需要 SemiGen checkout，也无需服务器数据来运行合成示例。真实数据和预训练权重需单独提供。

