"""Benchmark the production 150M update shape on homogeneous CUDA GPUs.

Baseline-only by default: loads the architecture from the model spec referenced by
config/train_pollock.py and runs a fixed-size update of 491,520 global targets (micro-batch 6 x context 2048
x 40 total gradient-accumulation steps). Per-rank accumulation is 40 / 20 / 10
steps at world sizes 1 / 2 / 4. A provenance-bound experiment JSON may still be
supplied with --experiment (enforces its expected_world_size); without it, this
script runs in baseline mode with no experiment file required. Execution is
always under torchrun --standalone (NCCL backend + LOCAL_RANK), including 1x;
there is no direct-python distributed path.
"""

import argparse
import json
import os
import statistics
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_config import load_experiment
from model import GPT, GPTConfig
from model_config import resolve_baseline

# Fixed synthetic-data seed per rank (7331 + rank); identical across all runs.
BENCHMARK_DATA_SEED = 7331
# Baseline-mode model init seed (config/train_pollock.py defines no model seed).
BASELINE_INIT_SEED = 1337
COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)


def resolve_update_shape(global_targets, micro_batch_size, context_length, world_size):
    """Resolve the pure update shape for a fixed global target count.

    Given a fixed global number of targets per update, returns the per-rank
    per-micro-step token count, the world-independent total gradient-accumulation
    steps (the per-rank count at world size 1), and the per-rank accumulation
    steps. Raises ValueError on non-positive non-integer inputs or any uneven
    divisibility. Pure Python: no torch, CUDA, or distributed dependency.
    """
    for name, value in (
        ("global_targets", global_targets),
        ("micro_batch_size", micro_batch_size),
        ("context_length", context_length),
        ("world_size", world_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")

    micro_step_tokens = micro_batch_size * context_length
    if global_targets % micro_step_tokens != 0:
        raise ValueError(
            f"global_targets {global_targets} is not divisible by "
            f"micro_batch_size {micro_batch_size} x context_length {context_length} "
            f"= {micro_step_tokens}"
        )
    total_accumulation_steps = global_targets // micro_step_tokens
    if total_accumulation_steps % world_size != 0:
        raise ValueError(
            f"total_accumulation_steps {total_accumulation_steps} is not divisible "
            f"by world_size {world_size}; per-rank accumulation must be an integer"
        )
    accumulation_steps_per_rank = total_accumulation_steps // world_size
    return {
        "micro_step_tokens": micro_step_tokens,
        "total_accumulation_steps": total_accumulation_steps,
        "accumulation_steps_per_rank": accumulation_steps_per_rank,
    }


def validate_step_counts(warmup_steps, measure_steps):
    """Validate benchmark step counts before distributed initialization.

    warmup_steps may be zero to skip warmup; measure_steps must be at least
    one so the measurement statistics always exist. Pure Python: no torch,
    CUDA, or distributed dependency.
    """
    for name, value, minimum in (
        ("warmup_steps", warmup_steps, 0),
        ("measure_steps", measure_steps, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(
                f"{name} must be an integer >= {minimum}, got {value!r}"
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the baseline 150M update shape (491,520 global "
            "targets per update: micro-batch 6 x context 2048 x 40 total "
            "gradient-accumulation steps) on 1x, 2x, or 4x CUDA GPUs. "
            "Baseline mode needs no experiment JSON; --experiment is an optional "
            "provenance-bound override whose expected_world_size is enforced. "
            "Execution is under torchrun (NCCL backend) in all modes, including "
            "1x; there is no direct-python distributed path."
        )
    )
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=10)
    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help=(
            "optional provenance-bound experiment JSON; when provided its "
            "expected_world_size is enforced. Default: baseline-only mode."
        ),
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help=(
            "per-rank micro-batch size for a throughput sweep. The global target "
            "count per update stays fixed, so only the accumulation split changes."
        ),
    )
    parser.add_argument(
        "--compile-mode",
        choices=COMPILE_MODES,
        default="default",
        help="torch.compile mode. Only effective when --no-compile is not set.",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile entirely (wins over --compile-mode).",
    )
    parser.add_argument(
        "--fused-cross-entropy",
        action="store_true",
        help=(
            "Use liger-kernel's fused linear-cross-entropy loss instead of a "
            "materialized lm_head matmul + F.cross_entropy. Requires the "
            "'liger-kernel' package."
        ),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def effective_compile_mode(args):
    """Return the torch.compile mode, or None when --no-compile is set.

    --no-compile always wins over --compile-mode.
    """
    return None if args.no_compile else args.compile_mode


def main():
    args = parse_args()
    validate_step_counts(args.warmup_steps, args.measure_steps)
    project_root = Path(__file__).resolve().parents[1]
    baseline = resolve_baseline(project_root / "config/train_pollock.py")

    # -- Experiment resolution -----------------------------------------------
    expected_world_size = None
    if args.experiment is not None:
        experiment = load_experiment(args.experiment, baseline)
        resolved = experiment["overrides"]
        expected_world_size = resolved["expected_world_size"]
        global_targets = resolved["global_targets_per_update"]
        default_micro_batch = resolved["batch_size"]
        seed = resolved["seed"]
        config_source = str(args.experiment)
        experiment_name = experiment.get("name")
        experiment_sha256 = experiment.get("sha256")
        init_kwargs = {
            "init_distribution": resolved["init_distribution"],
            "init_std": resolved["init_std"],
            "init_residual_scale": resolved["init_residual_scale"],
            "init_zero_attention_output": resolved["init_zero_attention_output"],
            "init_zero_mlp_output": resolved["init_zero_mlp_output"],
            "use_fused_cross_entropy": args.fused_cross_entropy,
        }
        # Optimizer values from experiment (override baseline)
        muon_lr = resolved["muon_learning_rate"]
        muon_wd = resolved["muon_weight_decay"]
        muon_momentum = resolved["muon_momentum"]
        adamw_lr = resolved["learning_rate"]
        adamw_wd = resolved["adamw_weight_decay"]
        beta1 = resolved["beta1"]
        beta2 = resolved["beta2"]
        grad_clip = resolved["grad_clip"]
        muon_adjust_lr_fn = "original"
    else:
        global_targets = (
            baseline["batch_size"]
            * baseline["block_size"]
            * baseline["gradient_accumulation_steps"]
        )
        default_micro_batch = baseline["batch_size"]
        seed = BASELINE_INIT_SEED
        config_source = "config/train_pollock.py"
        experiment_name = None
        experiment_sha256 = None
        init_kwargs = {"use_fused_cross_entropy": args.fused_cross_entropy}
        # Optimizer values from baseline
        muon_lr = baseline["muon_learning_rate"]
        muon_wd = baseline["muon_weight_decay"]
        muon_momentum = baseline["muon_momentum"]
        adamw_lr = baseline["learning_rate"]
        adamw_wd = baseline["adamw_weight_decay"]
        beta1 = baseline["beta1"]
        beta2 = baseline["beta2"]
        grad_clip = baseline["grad_clip"]
        muon_adjust_lr_fn = baseline.get("muon_adjust_lr_fn", "original")

    sequence_length = baseline["block_size"]
    micro_batch_size = (
        args.micro_batch_size
        if args.micro_batch_size is not None
        else default_micro_batch
    )
    compile_mode = effective_compile_mode(args)

    # -- Distributed init ----------------------------------------------------
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=120))
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])

    if expected_world_size is not None and world_size != expected_world_size:
        raise ValueError(
            f"experiment {args.experiment.name!r} requires world size "
            f"{expected_world_size}, got {world_size}"
        )

    # -- Update shape --------------------------------------------------------
    shape = resolve_update_shape(
        global_targets, micro_batch_size, sequence_length, world_size
    )
    accumulation_steps = shape["accumulation_steps_per_rank"]

    # -- Model ----------------------------------------------------------------
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = GPT(
        GPTConfig(
            block_size=sequence_length,
            vocab_size=baseline["vocab_size"],
            n_layer=baseline["n_layer"],
            n_head=baseline["n_head"],
            n_kv_head=baseline["n_kv_head"],
            n_embd=baseline["n_embd"],
            n_inner=baseline["n_inner"],
            mlp_variant=baseline["mlp_variant"],
            rope_theta=baseline["rope_theta"],
            dropout=baseline["dropout"],
            bias=baseline["bias"],
            **init_kwargs,
        )
    )
    model.validate_num_params(baseline["max_model_params"])
    model = model.to(device)
    param_count = model.get_num_params(non_embedding=False)

    optimizers = model.configure_optimizers(
        adamw_weight_decay=adamw_wd,
        learning_rate=adamw_lr,
        betas=(beta1, beta2),
        device_type="cuda",
        muon_learning_rate=muon_lr,
        muon_weight_decay=muon_wd,
        muon_momentum=muon_momentum,
        muon_adjust_lr_fn=muon_adjust_lr_fn,
    )

    if compile_mode is not None:
        model = torch.compile(model, mode=compile_mode)

    # Match the production reducer mode so this measures the launched update path.
    ddp_model = DDP(
        model,
        device_ids=[local_rank],
        forward_sync_buffers=False,
        gradient_as_bucket_view=True,
        static_graph=False,
        batched_grad_copy=True,
    )

    # -- Synthetic data (fixed, no network) -----------------------------------
    gen = torch.Generator(device=device).manual_seed(BENCHMARK_DATA_SEED + rank)
    inputs = torch.randint(
        0, baseline["vocab_size"], (micro_batch_size, sequence_length),
        generator=gen, device=device,
    )
    targets = torch.randint(
        0, baseline["vocab_size"], (micro_batch_size, sequence_length),
        generator=gen, device=device,
    )

    # -- Benchmark loop -------------------------------------------------------
    bf16 = torch.cuda.is_bf16_supported()
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if bf16
        else nullcontext()
    )

    warmup = args.warmup_steps
    measure = args.measure_steps

    for _ in range(warmup):
        _run_update(ddp_model, optimizers, inputs, targets, accumulation_steps,
                    autocast_ctx, grad_clip)
    torch.cuda.synchronize(device)
    dist.barrier()
    torch.cuda.reset_peak_memory_stats(device)

    step_times = []
    for _ in range(measure):
        t0 = time.perf_counter()
        _run_update(ddp_model, optimizers, inputs, targets, accumulation_steps,
                    autocast_ctx, grad_clip)
        torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - t0)

    # -- Collect stats across ranks -------------------------------------------
    elapsed = torch.tensor(step_times, device=device)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)

    peak_alloc = torch.tensor(
        torch.cuda.max_memory_allocated(device) / (1024**3), device=device
    )
    peak_resv = torch.tensor(
        torch.cuda.max_memory_reserved(device) / (1024**3), device=device
    )
    dist.all_reduce(peak_alloc, op=dist.ReduceOp.MAX)
    dist.all_reduce(peak_resv, op=dist.ReduceOp.MAX)

    # -- Report ---------------------------------------------------------------
    if rank == 0:
        step_list = elapsed.tolist()
        result = {
            "schema_version": 1,
            "revision_id": "pretrain-150m",
            "config_source": config_source,
            "experiment_name": experiment_name,
            "experiment_sha256": experiment_sha256,
            "compiled": compile_mode is not None,
            "compile_mode": compile_mode,
            "fused_cross_entropy": args.fused_cross_entropy,
            "topology": f"{world_size}x{torch.cuda.get_device_name(device)}",
            "world_size": world_size,
            "cuda": torch.version.cuda,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device),
            "precision": "bfloat16" if bf16 else "float32",
            "bf16_supported": bf16,
            "global_targets_per_step": global_targets,
            "micro_batch_size_per_rank": micro_batch_size,
            "sequence_length": sequence_length,
            "total_accumulation_steps": shape["total_accumulation_steps"],
            "accumulation_steps_per_rank": accumulation_steps,
            "targets_per_micro_step": shape["micro_step_tokens"],
            "mlp_variant": baseline["mlp_variant"],
            "n_layer": baseline["n_layer"],
            "n_head": baseline["n_head"],
            "n_kv_head": baseline["n_kv_head"],
            "n_embd": baseline["n_embd"],
            "n_inner": baseline["n_inner"],
            "parameters": param_count,
            "device_total_memory_gib": round(
                torch.cuda.get_device_properties(device).total_memory / (1024**3), 2
            ),
            "peak_vram_allocated_gib_per_rank": round(peak_alloc.item(), 3),
            "peak_vram_reserved_gib_per_rank": round(peak_resv.item(), 3),
            "min_step_seconds": float(min(step_list)),
            "max_step_seconds": float(max(step_list)),
            "mean_step_seconds": float(statistics.mean(step_list)),
            "median_step_seconds": float(statistics.median(step_list)),
            "targets_per_second": global_targets / statistics.mean(step_list),
            "muon_learning_rate": muon_lr,
            "muon_weight_decay": muon_wd,
            "muon_momentum": muon_momentum,
            "muon_momentum_start": baseline.get("muon_momentum_start", 0.95),
            "muon_momentum_warmup_iters": baseline.get("muon_momentum_warmup_iters", 0),
            "muon_adjust_lr_fn": muon_adjust_lr_fn,
            "adamw_learning_rate": adamw_lr,
            "adamw_weight_decay": adamw_wd,
            "adamw_betas": [beta1, beta2],
            "gradient_clip": grad_clip,
            "warmup_steps": warmup,
            "measure_steps": measure,
        }
        output_path = args.output or Path(
            f"benchmark-results/ddp_{world_size}x_150m.json"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
        print("BENCHMARK_RESULT=" + json.dumps(result, indent=2, sort_keys=True))

    dist.destroy_process_group()


def _run_update(ddp_model, optimizers, inputs, targets, accumulation_steps,
                autocast_ctx, grad_clip):
    """Run one full update (accumulation_steps micro-batches + optimizer steps)."""
    ddp_model.zero_grad(set_to_none=True)
    for micro_step in range(accumulation_steps):
        with autocast_ctx:
            _, loss = ddp_model(inputs, targets=targets)
        loss = loss / accumulation_steps
        ddp_model.require_backward_grad_sync = (
            micro_step == accumulation_steps - 1
        )
        loss.backward()
    ddp_model.require_backward_grad_sync = True
    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), grad_clip)
    for opt in optimizers.values():
        opt.step()


if __name__ == "__main__":
    main()