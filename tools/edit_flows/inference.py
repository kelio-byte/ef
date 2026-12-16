"""用途：加载模型 checkpoint，并按 K=1、M 可配置分支策略生成候选。
输入：产品 token 序列、checkpoint、词表和采样参数。
输出：候选预测文件及采样元数据。
"""

from pathlib import Path
from dataclasses import asdict
from .state import SamplingConfig
from .utils.files import sha256
import json
import math
import time
import torch
from tqdm import tqdm
from .data.dataset import load_vocab
from .model import EditFlowsTransformer
from .scheduler import make_scheduler
from .sampler import sample_branches
from .sampler_helpers import _mix_child_seed
from .utils.tokens import PAD_TOKEN, BOS_TOKEN, UNK_TOKEN

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/uspto50k_m500_ins_del_only"
CHECKPOINT = ROOT / "frozen_models/edit_flows/insdel_checkpoint_step500000.pt"


def load_model(checkpoint, vocab, device):
    """作用：校验并载入模型权重。输入：checkpoint、词表路径和设备。输出：模型、配置及 token 映射。"""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("action_space") != "insert_delete":
        raise ValueError("Checkpoint is not an insert/delete-only model")
    required = {
        "use_product_memory": True,
        "use_rate_reparam": False,
        "time_input": "t",
    }
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError(f"Unsupported checkpoint setting {key}: {cfg.get(key)!r}")
    make_scheduler(cfg.get("scheduler"))
    if cfg.get("sample_scheduler", cfg["scheduler"]) != cfg["scheduler"]:
        raise ValueError("Checkpoint training and sampling schedulers differ")
    if vocab is None:
        data_dir = Path(cfg.get("data_dir", DATA)).expanduser()
        # Original 500K weights embed the pre-migration relative data path.
        if data_dir == Path("data/uspto50k_m500_ins_del_only"):
            data_dir = DATA
        vocab = ROOT / data_dir / cfg.get("vocab_file", "example.vocab.src")
    token2id, vocab_size = load_vocab(str(vocab))
    if ckpt["model_vocab"] != vocab_size:
        raise ValueError("Checkpoint and vocabulary sizes differ")
    # Validate the official token order as well as its size.
    expected = cfg.get("vocab_sha256", "efb4e3ef2b62c57799287c53089f69abeaadfce1644679907f0fa241003d6483")
    if sha256(vocab) != expected:
        raise ValueError("Vocabulary token order differs from the checkpoint vocabulary")
    names = (
        "hidden_dim",
        "num_layers",
        "num_heads",
        "dim_feedforward",
        "max_seq_len",
        "dropout",
        "attention_dropout",
        "activation",
        "pos_encoding_scale",
        "use_product_memory",
        "product_memory_encoder_layers",
        "product_memory_fusion_after_layers",
    )
    model = EditFlowsTransformer(
        vocab_size=vocab_size, **{k: cfg[k] for k in names}
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, cfg, token2id


def make_batch(products, device):
    """作用：将 token 列表转换为补 PAD 的模型输入。输入：一批 token 编号列表和设备。输出：含 BOS 的张量批次。"""
    batch = torch.full(
        (len(products), max(map(len, products)) + 1), PAD_TOKEN, dtype=torch.long
    )
    batch[:, 0] = BOS_TOKEN
    for i, ids in enumerate(products):
        batch[i, 1 : len(ids) + 1] = torch.tensor(ids, dtype=torch.long)
    return batch.to(device)


CHANGED_STATE_BONUS = 0.5


def sample_batch(model, batch, device, sampling, n_runs, seed, start,
                 *, statistics=None, traces=None):
    """Product-major/run-minor layout shared by file inference and the API."""
    x_unique = make_batch(batch, device)
    x_0 = x_unique.repeat_interleave(n_runs, dim=0)
    mask = x_unique == PAD_TOKEN
    with torch.no_grad():
        memory = model.encode_product(x_unique, mask).repeat_interleave(n_runs, dim=0)
    seeds = [_mix_child_seed(seed, start + i, r + 1)
             for i in range(len(batch)) for r in range(n_runs)]
    result = sample_branches(
        model, x_0, seeds, product_memory=memory,
        product_memory_padding_mask=mask.repeat_interleave(n_runs, dim=0),
        changed_state_bonus=CHANGED_STATE_BONUS, max_seq_len=model.max_seq_len,
        statistics=statistics, trace_steps=traces, record_actions=traces is not None,
        **asdict(sampling),
    )
    return result, seeds


def predict(
    products_file,
    output_dir,
    checkpoint=CHECKPOINT,
    vocab=DATA / "example.vocab.src",
    n_runs=9,
    batch_size=32,
    n_steps=100,
    device="cuda",
    max_products=None,
    n_children=2,
    child_selection_backend="auto",
    record_performance=False,
    record_trajectory_diagnostics=False,
    seed=42,
    augmentation=20,
):
    """作用：按 K=1、M 子候选分支策略采样并写出预测。输入：产品文件、模型资产和采样选项。输出：预测路径，并写入元数据。

    n_runs 控制独立运行数；n_children 控制每步采样的子候选数 M；
    child_selection_backend 可固定候选选择的执行后端用于公平计时。
    """
    if not isinstance(n_runs, int) or isinstance(n_runs, bool) or n_runs < 1:
        raise ValueError("n_runs must be a positive integer")
    sampling = SamplingConfig(n_steps=n_steps, n_children=n_children,
                              child_selection_backend=child_selection_backend)
    if type(augmentation) is not int or augmentation < 1:
        raise ValueError("augmentation must be a positive integer")
    device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prediction_file = output / "predictions.txt"
    if prediction_file.exists() or (output / "sampling_metadata.json").exists():
        raise FileExistsError(f"Refusing to overwrite {prediction_file}")
    if batch_size != 32:
        raise ValueError("Frozen reproduction batch_size is 32")
    if record_trajectory_diagnostics:
        raise ValueError("Three-action trajectory diagnostics are unavailable in this runtime")
    torch.set_float32_matmul_precision("high")
    model, cfg, token2id = load_model(checkpoint, vocab, device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    products = Path(products_file).read_text().splitlines()
    if max_products is not None:
        if max_products < 1 or max_products > len(products):
            raise ValueError("max_products outside input bounds")
        products = products[:max_products]
    if not products:
        raise ValueError("Empty input file")
    product_ids = [
        [token2id.get(t, UNK_TOKEN) for t in p.strip().split()] for p in products
    ]
    id2token = {i: t for t, i in token2id.items()}
    batch_seconds = []
    sampler_statistics = {} if record_performance else None
    if device.type == "cuda":
        if record_performance:
            torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with prediction_file.open("x") as out:
        for start in tqdm(range(0, len(products), batch_size), desc="Sampling"):
            batch_started = time.perf_counter() if record_performance else None
            batch = product_ids[start : start + batch_size]
            result, _ = sample_batch(model, batch, device, sampling, n_runs,
                                     seed, start, statistics=sampler_statistics)
            for row in result.cpu().tolist():
                out.write(
                    " ".join(
                        id2token.get(i, "<UNK>")
                        for i in row
                        if i not in (PAD_TOKEN, BOS_TOKEN)
                    )
                    + "\n"
                )
            if batch_started is not None:
                batch_seconds.append(time.perf_counter() - batch_started)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_seconds = time.perf_counter() - started
    metadata = {
        "action_space": "insert_delete",
        "sampling_method": "k1m_state_count",
        "seed": seed,
        "n_steps": n_steps,
        "time_grid": "uniform",
        "n_runs": n_runs,
        "outputs_per_product": n_runs,
        "n_products": len(products),
        "augmentation": augmentation,
        "batch_size": batch_size,
        "scheduler": cfg["scheduler"],
        "matmul_precision": torch.get_float32_matmul_precision(),
        "checkpoint_sha256": sha256(checkpoint),
        "products_sha256": sha256(products_file),
        "vocab_sha256": sha256(vocab),
        "predictions_sha256": sha256(prediction_file),
        "seconds": elapsed_seconds,
        "torch": str(torch.__version__),
    }
    if sampler_statistics is not None:
        sorted_batch_seconds = sorted(batch_seconds)
        metadata["performance"] = {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda": str(torch.version.cuda),
            "batch_seconds": batch_seconds,
            "batch_seconds_p50": sorted_batch_seconds[len(batch_seconds) // 2],
            "batch_seconds_p95": sorted_batch_seconds[
                math.ceil(0.95 * len(batch_seconds)) - 1
            ],
            "model_calls": sampler_statistics["model_calls"],
            "nfe_total": sampler_statistics["nfe_total"],
            "nfe_mean": sampler_statistics["nfe_total"] / (len(products) * n_runs),
            "nfe_histogram": sampler_statistics["nfe_histogram"],
            "selected_candidate_events_before_truncation": {
                "insert": sampler_statistics["selected_insert_events"],
                "delete": sampler_statistics["selected_delete_events"],
                "simultaneous_insert_delete": sampler_statistics["selected_simultaneous_events"],
            },
            "peak_gpu_memory_mb": (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else None
            ),
        }
    metadata.update(
        n_branches=1,
        n_children=n_children,
        score_mode="full_probability",
        changed_state_bonus=CHANGED_STATE_BONUS,
        child_selection="log_occurrence_count_plus_changed_state_bonus",
        child_tie_break="lowest_child_seed",
        child_selection_backend=(
            "cpu_state_grouping"
            if child_selection_backend == "cpu"
            else "device_tensor_grouping"
        ),
    )
    (output / "sampling_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return prediction_file
