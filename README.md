# EFretro | Edit Flow 单步逆合成

主线是 **Product Memory + SPE-M500 + 插入/删除**。原始产物提供条件，随时间演化的是 token 状态。可批量预测，也可观察速率、暂停、保存、外部编辑和分支续跑。无需重训 500K checkpoint。

[回归样本](tests/fixtures/baseline/) · [训练配置](configs/train.yaml) · [推理配置](configs/inference.yaml)

历史实验、旧训练运行和原始结果已移至同级目录 `../efretro_archived/`，详见该目录的 `ARCHIVE.md` 和 `relocations.json`。安装依赖后主线运行不需要归档目录。

## 目录

```text
configs/                  train.yaml、inference.yaml
tools/
  registry.py             注册、按需加载和复用工具实例
  edit_flows/
    api.py                无标签生成、编辑、速率和推进
    state.py              不可变状态、动作、转移、轨迹与 JSON
    tokenizer.py          SPE 编码、按词表解码
    model.py              双编辑头和 Product Memory
    scheduler.py          时间桥调度器
    alignment.py          预对齐数据的训练入口
    data/                 词表、数据集、SPE 预处理、最短插删对齐
    sampler.py、ops.py     K=1 分支采样、合法掩码、编辑执行
    training/             Bregman 损失、训练循环、验证与 CEMR
    inference.py          严格加载权重、批推理与采样证据
    utils/                特殊 token、校验和、checkpoint 写入
  forward_prediction/     Molecular Transformer 正向产物预测
  molecule_analysis/
    api.py                普通 SMILES 分析接口
    smiles.py             RDKit 解析、规范化、组分和结构、global 逆变换
evaluation/ranking.py     仅候选，去重、聚合、排序
evaluation/metrics.py     离线标签校验和 metrics_version=2
scripts/                  预处理、训练、推理、评价与 GPU 维护
tests/                    API、数据、训练、评价和固定样本回归
data/raw/                 USPTO_50K、global 增强视图与 SPE 规则
data/processed/           M500 和插删预对齐数据
frozen_models/edit_flows/ 500K 基线权重
frozen_models/forward_prediction/  STEREO 正向权重
outputs/                  本地小规模推理与评分
training_runs/            共享守护、运行、TensorBoard 和完整评估
```

## 环境与资产

从仓库根目录运行，使用 Python 3.10。依赖以 [pyproject.toml](pyproject.toml) 为准，包含 PyTorch 2.7.1、NumPy、RDKit、PyYAML、tqdm 和 TensorBoard。原始 SMILES 和 SPE 预处理使用已有可选依赖 SmilesPE 0.0.3；使用预分词文件不需要它。

```bash
python -m pip install -r requirements.txt
```

本机也可激活 `/root/autodl-tmp/new_env`，离线使用已有 SmilesPE：
```bash
export PYTHONPATH="$PWD/../efretro_archived/experiments/Archived/data_preparation/srcfixed_paired_datasets_20261207/vendor/unpacked:${PYTHONPATH:-}"
```

- 基线：`frozen_models/edit_flows/insdel_checkpoint_step500000.pt`、`data/processed/uspto50k_m500_ins_del_only/example.vocab.src`、`data/raw/SPE_ChEMBL.txt` 前 500 次合并。只加载可信 checkpoint。加载时严格检查网络权重、动作空间、时间参数、scheduler、词表大小及 SHA-256。
- 训练路径见 [train.yaml](configs/train.yaml)，推理路径和参数见 [inference.yaml](configs/inference.yaml)。CLI 覆盖 YAML。路径相对工作目录；可传绝对路径。数据搬迁后显式传 `--data-dir` 或 `--vocab`。自定义分词规则需和训练时一致，不能仅凭词表大小推断。
- 下例默认 CPU。共享机器使用 CUDA **之前**必须按[共享锁与守护说明](training_runs/alive_maintenance/README.md)登记占用并确保退出自动恢复；这些 Python 入口本身不接管 GPU。

## 数据与训练

现有对齐数据可直接使用。重新生成请指定新目录。第一步从已有 global 视图做 SPE（示例仅每个分割前两行，得到的是小词表，不能用于基线权重）；第二步从完整 M500 目录重建插删对齐，可独立执行。

```bash
python scripts/preprocess.py spe --source-dir 'data/raw/USPTO_50K_PtoR_aug20_#global#' --output-dir outputs/spe_demo --codes data/raw/SPE_ChEMBL.txt --merges 500 --max-lines 2
python scripts/preprocess.py align --source data/processed/uspto50k_m500 --output outputs/insdel_rebuild --workers 4
```

对齐从尾部回溯，平局优先匹配、删除、插入。保存前检查 GAP 还原、无替换、LCS 最优性与原始文件哈希。已有子集随源目录复制；脚本不生成新的增强视图。

以下为正式训练命令，非快速测试。恢复时指定 `--checkpoint` 和匹配的训练配置，使用独立运行目录。原始配置保存在 `../efretro_archived/config.yaml`；新配置默认更新 1 后完整验证，之后每 10K 更新一次。使用 linear 时间桥及原 Noam 学习率，验证后恢复训练 RNG；查看 `tensorboard/`、`training_monitor.jsonl`、`validation_history.jsonl` 中损失、CEMR、学习率和梯度。当前默认按验证 CEMR 选模型。

```bash
python scripts/train.py --config configs/train.yaml --device cpu --run_dir training_runs/my_insdel
```

## 推理与评价

```bash
python scripts/inference.py --config configs/inference.yaml --split dev1000 --max-products 40 --output outputs/dev40
python scripts/evaluate.py --score-only --split dev1000 --output outputs/dev40 --workers 2
```

`--max-products` 按**视图行**计。推理只读产物，写 `predictions.txt` 和 `sampling_metadata.json`。单独输入用 `--products path/to/src.txt`（每行一个空格分隔的 SPE 视图），无增强时加 `--augmentation 1`；评价自定义输入显式提供同序 `--targets`。已有指标用新的 `--metrics-output` 路径复评。去掉 `--score-only` 可在新目录串行推理与评分。默认分割为 dev1000；全量需显式 `--split test`，目录按 `training_runs/<run_id>/test_step500000/` 组织。

基线每 32 个视图一批，seed 42，每视图独立运行 9 次，固定 100 步等间隔时间网格，K=1、M=2。步长为 1/N，末步补齐到 t=1。可切换 `--n-children`、`--n-runs`、`--n-steps` 和 `--child-selection-backend auto|cpu`。训练时间桥仍由 checkpoint 指定，和采样时间网格是两个概念。

- 步内：相同 token 状态合并，按 log(出现次数) + 0.5 × 是否不同于原始产物选一个，平分取最低子种子。
- 终态：global 逆变换、去原子映射、规范化、按完整分子串去重。view-support 优先支持视图数，再原始次数；raw-frequency 交换二者。仍相同按规范串升序。MaxFrag 是最大原子数组分，不替代完整反应物命中。保留显式 `legacy_best_rank` 供历史比较。
- 仅 `evaluation.metrics` 使用标签。每反应 20 × 9 = 180 个原始槽位，重复和无效项均保留在分母中。v2 同时报告两套 Top-1 到 Top-10、正确候选率、至少命中一次的视图比例、Oracle-any、Invalid 和 Top-1 分组统计。

旧配置需移除时间网格选择和步长限制字段。仅支持均匀时间网格，旧版非均匀轨迹不能直接恢复。`frozen_models/` 只放冻结权重，训练过程中的 checkpoint 仍保存在各自运行目录。

## 工具注册表

旧的 `edit_flows.*` 与 `chemistry.*` 导入分别改为 `tools.edit_flows.*` 与 `tools.molecule_analysis.*`。从仓库外使用时，迁移后重新执行上面的可编辑安装。权重和数据独立于 Python 包。

```python
from tools.registry import get_tool, list_tools

print(list_tools())  # ('edit_flows', 'forward_prediction', 'molecule_analysis')
chem = get_tool("molecule_analysis")
print(chem.canonicalize("OCC"), chem.structure("CCO"))
editor = get_tool("edit_flows", device="cpu")
assert editor is get_tool("edit_flows")
state = editor.initial_state("CCO")
print(editor.advance(state, 10).final_state)
```

列出工具不加载 PyTorch、RDKit 或权重。分子分析提供 `parse`、`is_valid`、`canonicalize`、`components` 和 `structure`。注册表不提供标签或实验评价。可用 `register_tool(name, factory)` 注册可信构造函数，名称不能重复。相同名称和相同可哈希关键字参数在同一进程内共享实例，参数顺序不影响缓存。切换权重路径或设备会单独加载；原路径下更换权重后用 `clear_tools()` 清空注册表缓存，调用方持有的实例仍然有效。

## 正向预测

```python
from tools.registry import get_tool

forward = get_tool("forward_prediction", device="cpu")
result = forward.predict("CCN(CC)CC.CCOCC.CS(=O)(=O)Cl.OCCCBr")
print(result.product, result.log_score, result.unknown_tokens)
# 已有 Edit Flow 的生成结果 out 时：
# products = forward.predict_batch([item.smiles for item in out.candidates])
```

输入为普通 SMILES，不要传 SPE 空格串或未还原的 global 串。默认 STEREO mixed；已知试剂时也可用 `get_tool("forward_prediction", separated=True)`，并将试剂作为 `predict(..., reagents=...)` 的独立参数。无效输入抛出 ValueError；无效或未完成的输出 product 为空，详见[模型来源与验证](tools/forward_prediction/README.md)。正向预测不参与原有候选排序或评价。

## Python API

也可以直接构造独立实例，不使用注册表缓存。

```python
from pathlib import Path
from tools.edit_flows.api import EditFlowAPI
from tools.edit_flows.state import EditAction, EditState, EditTrajectory, SamplingConfig

api = EditFlowAPI(device="cpu")  # 可传 checkpoint=、vocab=、codes=、merges=
product = "CCOC(=O)c1ccccc1"
cfg = SamplingConfig(n_steps=100, n_children=2)
out = api.generate(product, sampling=cfg, return_trajectories=True)
print(out.candidates[:3], out.invalid_by_run)
print(out.raw[0][0], out.trajectories[0][0].final_state)

start = api.initial_state(product, sampling=cfg, seed=42)
first = api.advance(start, 30)
s30 = first.at(30)
rates = api.predict_rates(s30)
print(rates.insert, rates.delete, rates.insert_token_probs.shape)
p_insert, p_delete = rates.event_probabilities(h=0.01)
second = api.advance(s30, 10)
s40 = second.final_state
print(s40.step, s40.t, api.predict_rates(s40).delete)
print([(tr.after.step, tr.actions) for tr in second.transitions])

Path("outputs").mkdir(exist_ok=True)
first.save("outputs/first30.json")  # 使用新文件，不覆盖
saved = EditTrajectory.load("outputs/first30.json").at(30)
assert saved == EditState.from_json(s30.to_json())
dot = api.tokenizer.token2id["."]
edited = api.apply_edit(saved, EditAction("insert", position=0, token_id=dot))
restored = api.apply_edit(edited, EditAction("delete", position=1))
original_path = api.advance(saved, 10)
branch_path = api.advance(edited, 10)
print(api.tokenizer.decode(branch_path.final_state.tokens[1:]))
```

- `generate` 接受一个 SMILES 或同一产物的有序视图列表，不自动生成 20 个视图。用 `tokenized=True` 直接读取已分词行，`view_offset` 是首行全局零基序号。返回的 `raw` 和可选轨迹按 [视图][运行] 排列；候选含 smiles、max_frag、view_support、raw_frequency。单视图不能当作正式 20 视图结果。
- `EditState.product` 始终是原始条件，`tokens` 是当前序列，二者均为含 BOS、无右 PAD 的整数元组。状态还保存时间、绝对步、获选种子、网格配置、张量宽度和 checkpoint 指纹。单条续跑按原始产物缓存最近的 Product Memory。外部动作不推进时间，不改种子，不检查化学有效性。
- 位置从 0 起：0 是 BOS，只可在其后插入；删除指向该位置本身。每个采样步的所有动作都相对 **before**，允许同位置先删原 token 再输出插入项。不能按原下标逐个串行重放；直接读 `after`。空动作也记录一步。采样超长按原算法尾截，`truncated` 记截去的数量，外部插入超长则拒绝。禁止插入 PAD/BOS/GAP/UNK。主线没有替换头。
- `predict_rates(state, t=...)` 可临时指定时间，不改变状态。两列速率与合法位置掩码各长 L，条件概率为 L × V，屏蔽非法输出并重归一化。步长 h 的单子候选事件概率为 1 − exp(−hλ)，不是 M 个子候选择优后的概率。
- `advance` 返回本段轨迹；`at(step)` 用绝对步号。达到终点或步数预算即停止。随机流由分支种子、绝对步、位置和流编号派生，不需要全局 RNG 快照，没有其他存活 beam。续跑要保留状态，不能把展示字符串重新分词。改变批形状、设备、精度或 PyTorch 版本可能改变浮点临界选择；单条恢复不重建同批其他轨迹。
- 独立化学工具：`tools.molecule_analysis.smiles` 的 `parse_smiles`、`canonicalize`、`is_valid`、`components`、`structure` 面向普通 SMILES；模型 global 串使用 `canonicalize_smiles_clear_map`。中间态解析失败不终止生成。

## 测试

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 EFRETRO_REGRESSION=1 python -m unittest discover -s tests -v
```

第二条额外运行固定 40 视图的 CPU 回归。缺失本地资产或可选依赖时对应测试会跳过。训练检查仅在系统临时目录对两条训练样本做一次更新，验证两条样本。
