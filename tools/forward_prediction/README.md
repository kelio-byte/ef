# Molecular Transformer: forward prediction

[Schwaller et al., ACS Central Science (2019)](https://doi.org/10.1021/acscentsci.9b00576) · [上游源码](https://github.com/pschwllr/MolecularTransformer/tree/aeb339daf0a029b391f8307fb3f467f461605dd2) · [许可证](LICENSE.md) · [作者发布包](https://ibm.box.com/v/MolecularTransformerModels/folder/167772358610)

layers.py 提取并适配了原 onmt/modules/{multi_headed_attn,position_ffn,util_class}.py 和 onmt/{encoders,decoders}/transformer.py 的推理层。保留原样本标准差 LayerNorm 和增量注意力缓存。model.py 使用 PyTorch 2.7 的受限权重加载，映射旧词表、嵌入和位置编码，移除增量计算不使用的因果遮罩。不需要旧 torchtext。代码许可见 LICENSE.md；模型与数据的使用条件请另查发布方说明。

从 Forward Prediction Models / experiments / experiments.zip 解压 models/ 下的下列文件到 frozen_models/forward_prediction/。压缩包 SHA-1 已与 IBM Box 元信息核对：7d0105d50ca7ca766459144523466108e7a5c283。权重 SHA-256：

- STEREO_mixed_augm_model_average_20.pt: 5670d31c46c36f72762916673ab9f8f83d4548244950ae9c9c47f0be6e2096e2
- STEREO_separated_augm_model_average_20.pt: 456d1027bf186945d394de17ab325046e3034e71c7ca93c4c735ad9a8b0dc8c3

## 使用和边界

默认 CPU，batch_size=16，beam_size=5，max_length=200，只返回 Top-1。可用 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 限制 CPU 线程。输入规范化并去除 atom map，保留立体信息。mixed 合并反应物和试剂，separated 按角色分开；无试剂时试剂侧为空。predict_batch 的 reagents 与 reactants 逐行对应。返回 product（规范串）、raw、log_score（累计对数分数，不是实验可行概率）、finished 和 unknown_tokens。未实现原命令的未知输出词注意力替换；未知输入词用 UNK 并显式报告。外部传入自定义 checkpoint 时需匹配 stereo 与 separated 设置。

## 小样本验证

CPU，Python 3.10。官方 data.zip 中 STEREO 两版本各自 src-test.txt 前 16 行直接使用原分词，与 experiments.zip 对应预测文件每五行中的第一行逐 token 核对，分别 16/16 相同。仅验证适配，不据此选模型。

选型使用本库 dev1000（val 投影），random.Random(42).sample(range(1000), 384)，前 128 条比较五种配置，后 256 条对排名前二复核。取每反应第一个视图，用 canonicalize_smiles_clear_map 还原，tgt.txt 反应物作为输入，src.txt 产物仅在离线比对使用。MIT 输入不保留立体，所有模型按完整规范产物 Top-1 判定，未添加试剂或从产物推断角色。两批 STEREO 均无无效输出，含未知输入词的反应分别为 3/128、5/256，未剔除。

| 模型 | 初筛 | 独立复核 | 合计 |
|---|---:|---:|---:|
| STEREO mixed | 104/128 | 209/256 | 313/384 |
| STEREO separated | 106/128 | 199/256 | 305/384 |
| MIT separated A+B（逐 token 平均 log 分数） | 91/128 | 未跑 | |
| MIT separated | 90/128 | 未跑 | |
| MIT mixed | 89/128 | 未跑 | |

这不是 Edit Flow 生成候选的往返准确率。预训练数据和本库均来自 USPTO，可能重合；不据此推断泛化能力或显著优势。另用 Edit Flow 对 dev1000 首个视图采样两次，将去重后的一个真实生成候选传给两种模型，均返回可解析产物。
