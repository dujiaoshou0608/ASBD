# ASBD 云边任务调度实验

本工程包含 ASBD 和六种对比算法，可运行综合性能、动态 CPU 压力及消融实验。实验入口和新结果使用 `asbd` 名称。

## 使用这份工程

将压缩包解压到一个新的目录，例如 `F:\Academic Research\ASBD_experiments`。不要将整包直接覆盖旧目录：复制覆盖不会移除旧文件，且旧实验计划中的绝对路径、脚本哈希已不适用于新布局。原工程备份用于历史续跑和追溯；新目录用于整理后的发布与新运行。

已有权重和实例均已放入工程。运行这些实例不需要连接 MySQL，也不需要重新训练。数据库账号未打包；仅在重新从数据库生成实例时，将 `benchmark/edge_cloud/database.example.yaml` 复制为同目录 `database.yaml` 并填写本机配置。

优先使用原来的 `edge_scheduling` 环境。在新的 Python 环境中可以安装 `requirements.txt`。整理验证所用版本和测试范围见 `docs/VALIDATION.md`；不同软硬件下计时结果不能直接与历史结果混合。

```powershell
conda activate edge_scheduling
cd "F:\Academic Research\ASBD_experiments"
python verify_models.py
```

该命令检查三个数据集的七种算法，使用每组 3 个合成任务验证加载及完成情况；它不是正式实验。

## 目录

| 路径 | 内容 |
| --- | --- |
| `experiments/run_exp1.py` | 实验一：单次选择一个数据集，30 窗口×3 重复×7 算法 |
| `experiments/run_exp2.py` | 实验二：EUA/Google 六阶段压力、ASBD 无压力配对 |
| `experiments/run_ablation.py` | Google 主消融：10 个互不重叠窗口×5 变体×3 重复 |
| `experiments/ablation_policy.py` | 原主消融策略实现，只改文件名，内容保持原字节 |
| `prepare_data.py`、`experiments/prepare_exp2.py` | 通用数据生成和实验二窗口准备 |
| `experiments/plot_exp2.py`、`experiments/backlog_metrics.py` | 实验二绘图与积压/清空时间计算 |
| `verify_models.py` | 21 组模型/策略加载和小规模完成检查 |
| `import_baseline_models.py` | 必要时导入重新训练的 PSNET/GAT-MADRL 权重 |
| `benchmark/edge_cloud/algorithms` | 七个正式算法，以及冻结公共工厂导入所需的旧 MOSS 兼容源码 |
| `benchmark/edge_cloud/simenv` | 原仿真环境，字节保持不变 |
| `benchmark/edge_cloud/experiment1/pressure_probe.py` | 冻结模型及训练代码依赖的压力环境辅助模块；不是实验一结果目录 |
| `train` | 五个学习算法的训练入口、共享组件和原环境配置 |
| `datasets/standard` | 原 `instances_task_sweep_v2`，保留训练/验证/测试及原 manifest |
| `datasets/exp1` | 三数据集原实验一实例与合并 manifest；未重采样 |
| `datasets/exp2` | 原六阶段实例与审计记录 |
| `reference_results/exp1` | 从原三个正式结果包提取的 CSV、计划和摘要 |
| `results` | 新运行生成的输出目录，不进入发布包 |
| `docs` | 清理映射、验证说明、源文件追溯和原项目说明 |
| `tests` | 公共环境单元测试 |

## 实验一

先预检（只加载并检查，不执行 630 次正式实验）：

```powershell
python experiments/run_exp1.py --dataset eua_dataset --preflight
python experiments/run_exp1.py --dataset google_cluster_trace --preflight
python experiments/run_exp1.py --dataset alibaba_cluster_trace --preflight
```

正式运行去掉 `--preflight`：

```powershell
python experiments/run_exp1.py --dataset eua_dataset
python experiments/run_exp1.py --dataset google_cluster_trace
python experiments/run_exp1.py --dataset alibaba_cluster_trace
```

默认输出为 `results/exp1/<dataset>`。中断后在同一新批次上追加 `--resume`。每个实例先对 3 次重复取平均，再对 30 个实例均值求均值和样本标准差，保持原统计方式；这些随机窗口可能重叠，不能将其解释为完全独立样本。

## 实验二

```powershell
python experiments/run_exp2.py --preflight
python experiments/run_exp2.py
python experiments/plot_exp2.py --out results/exp2
```

默认使用两个数据集各 30 个实例，3 次重复，7 个动态场景算法加 ASBD 正常配对，共 1440 次运行。输出 `results/exp2`。支持 `--resume`、`--summarize-only` 和原有 `--smoke`。六阶段压力、非抢占背景占用、积压积分和尾部清空计算未改动。图中使用 ASBD 标签。

原 `manifest.json` 内的 `reference_manifest` 是历史来源记录，其中保留的 F 盘旧路径不用于当前实例加载。实际实例按 manifest 同目录的相对路径读取。

## 主消融

```powershell
python experiments/run_ablation.py --preflight
python experiments/run_ablation.py
```

输出 `results/ablation`。完整模型与原策略的轨迹一致性、固定评分、去历史、去队列、去均衡约束等检查保持原逻辑。这里只包含论文采用的主消融，不包含恢复消融。

## 数据准备

已有实例直接使用，不需要执行以下命令。只有需要从原数据库生成新实例时才使用，并且选择一个新输出目录。

```powershell
python prepare_data.py --help
python experiments/prepare_exp2.py --audit-only
```

`prepare_data.py` 使用 `benchmark/edge_cloud/data.py` 中唯一的数据生成实现。`experiments/prepare_exp2.py` 仍按原协议排除参考集的旧测试源 ID、验证源快照并生成不重叠窗口。

## 训练（可选）

工程已包含训练好的权重，可直接运行实验。需要重新训练时，在工程根目录执行以下命令。

```powershell
python train/psnet_edgecloud/train.py --manifest datasets/standard/manifest.json --config train/config.json --episodes 100 --validate-every 20 --device cpu
python train/gat_madrl_edgecloud/train.py --manifest datasets/standard/manifest.json --config train/config.json --episodes 100 --validate-every 20 --device cpu
python train/fdedge_edgecloud/train.py --manifest datasets/standard/manifest.json --config train/config.json --episodes 100 --validate-every 20 --device cpu
python train/sac_edgecloud/train.py --manifest datasets/standard/manifest.json --config train/config.json --episodes 100 --validate-every 20 --device cpu
python train/asbd_edgecloud/train.py --manifest datasets/standard/manifest.json --config train/config.json --datasets eua_dataset google_cluster_trace alibaba_cluster_trace --episodes 100 --validate-every 20 --device cpu
```

这些命令不会自动替换当前发布权重。新训练输出须经过各自验证/导出流程才能用于新的实验；不要为绕过检查而修改既有 `freeze.json`。PSNET/GAT-MADRL 新权重需要导入时：

```powershell
python import_baseline_models.py --datasets eua_dataset google_cluster_trace alibaba_cluster_trace --source train/outputs_simple --config train/config.json
```

训练目录从以往提供的对应源码包恢复：QATD3 的六个文件、公共训练组件及原配置已对照当前模型的记录核验。没有包含旧训练日志和全部中间 checkpoint，也不声称还原用户本机 train 目录内所有历史辅助文件。

## ASBD 名称与已有模型

实验脚本、结果中的算法名称和图例使用 `asbd` / `ASBD`。训练入口为 `train/asbd_edgecloud/`。已有权重及冻结记录绑定原训练和策略源码的哈希，因此内部兼容目录 `train/qatd3_moss_edgecloud/`、`benchmark/edge_cloud/algorithms/qatd3_moss/` 及权重文件名保留旧名称。新入口调用这些原实现，训练输出和模型导出路径也保留旧名称，训练程序帮助信息可能显示旧名称。历史结果文件保留原始标识。

重新训练后，可以使用 `python train/asbd_edgecloud/export_models.py --help` 查看冻结和导出参数。导出会检查训练记录，已有不同权重时会拒绝覆盖，应先备份或另建工程。

## 验证与出处

```powershell
python -m unittest discover -s tests -v
```

清理过程未重跑完整正式实验或重训。完整验证范围见 `docs/VALIDATION.md`，删除和迁移清单见 `docs/CLEANUP.md`。原项目说明和引用保留于 `docs/UPSTREAM_README.md`；基线 FCFS 的适配说明见 `docs/FCFS_provenance.md`。未擅自添加或变更第三方代码许可证。

## 本次统一目录

三个实验入口全部位于 `experiments/`，请从工程根目录执行上述命令。辅助策略、积压指标、实验二准备和绘图也在同一目录。

`benchmark/edge_cloud/experiment1/pressure_probe.py` 是历史命名的公共压力环境模块，并非实验一入口。训练代码导入它，已有模型的 freeze.json 也校验其路径和内容，因此保留原路径、原字节；不要删除或单独重命名。该目录不存放实验结果。

本版未改动算法、权重、实例及冻结记录。旧版本中断批次请在原工程续跑；新布局使用新结果目录。
