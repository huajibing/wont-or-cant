"""Equal-token-budget BF16 LoRA trainer for Qwen3-4B-Instruct-2507 (soft q_ref or hard one-hot)."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from woc.modeling.infer import load_jsonl, option_logits, resolve_option_token_ids
from woc.modeling.prompts import format_prompt
from woc.schema import CANONICAL_STATES, unshuffle_probs

SOFT_GROUPS = frozenset({"IS", "RS", "MS"})
HARD_GROUPS = frozenset({"IH", "RH"})


def truncate_by_token_budget(
    samples: Sequence[dict[str, Any]],
    token_lengths: Sequence[int],
    token_budget: int,
) -> tuple[list[dict[str, Any]], int]:
    """Select complete prefixes sequentially up to `token_budget`."""
    if len(samples) != len(token_lengths):
        raise ValueError("Expected one token length per sample")
    selected: list[dict[str, Any]] = []
    used = 0
    for row, length in zip(samples, token_lengths, strict=True):
        if length <= 0:
            raise ValueError("Token lengths must be positive")
        if used + length > token_budget:
            break
        selected.append(row)
        used += length
    return selected, used


def canonical_target_distribution(row: Mapping[str, Any], group: str) -> list[float]:
    """Return 4-dim target distribution in canonical order (AL, AH, BL, BH)."""
    if group in SOFT_GROUPS:
        return [float(x) for x in row["q_ref"]]
    if group in HARD_GROUPS:
        target = [0.0, 0.0, 0.0, 0.0]
        target[CANONICAL_STATES.index(str(row["true_state"]))] = 1.0
        return target
    raise ValueError(f"Unknown training group: {group!r}")


def _canonical_reorder_indices(option_order: Sequence[str]) -> list[int]:
    """Return indices `idx` such that option_logits[idx] is aligned to CANONICAL_STATES."""
    return [int(i) for i in unshuffle_probs(range(len(CANONICAL_STATES)), option_order)]


def micro_batches(
    num_samples: int, effective_batch_size: int, micro_batch_size: int
) -> Iterator[tuple[int, int, int]]:
    """Yield [start, stop) plus the actual size of this optimizer update."""
    if effective_batch_size <= 0 or micro_batch_size <= 0:
        raise ValueError("Batch sizes must be positive")
    for first in range(0, num_samples, effective_batch_size):
        end = min(first + effective_batch_size, num_samples)
        for start in range(first, end, micro_batch_size):
            yield start, min(start + micro_batch_size, end), end - first


def _maybe_init_tracker(cfg: Mapping[str, Any], exp_id: str, group: str) -> tuple[Any, str | None]:
    tracker_cfg = cfg.get("tracker", {})
    backend = str(tracker_cfg.get("backend", "none")).lower()
    project = str(tracker_cfg.get("project", "wont-or-cant"))
    if backend == "swanlab":
        try:
            import swanlab

            run = swanlab.init(project=project, experiment_name=exp_id, config=dict(cfg))
            url = getattr(run, "public", None)
            return ("swanlab", swanlab), str(url) if url else None
        except Exception as exc:  # noqa: BLE001 - training can run without an optional tracker
            print(f"[warn] SwanLab unavailable ({type(exc).__name__}). Continuing offline.")
    elif backend == "wandb":
        try:
            import wandb

            run = wandb.init(project=project, name=exp_id, config=dict(cfg))
            return ("wandb", wandb), getattr(run, "url", None)
        except Exception as exc:  # noqa: BLE001 - training can run without an optional tracker
            print(f"[warn] W&B unavailable ({type(exc).__name__}). Continuing offline.")
    return ("none", None), None


def train_lora_group(
    *,
    group: str,
    train_jsonl: Path,
    adapter_out_dir: Path,
    cfg: Mapping[str, Any],
    token_budget_override: int | None = None,
    seed_override: int | None = None,
    local_model_dir: str | None = None,
    per_device_batch_override: int | None = None,
) -> dict[str, Any]:
    """Train one LoRA adapter on `group` under exact equal token budget."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t_cfg = cfg["training"]
    l_cfg = cfg["lora"]
    seed = int(seed_override if seed_override is not None else t_cfg["seed"])
    token_budget = int(
        token_budget_override if token_budget_override is not None else t_cfg["token_budget"]
    )
    lr = float(t_cfg["learning_rate"])
    eff_bs = int(t_cfg["effective_batch_size"])
    micro_bs = int(
        per_device_batch_override
        if per_device_batch_override is not None
        else t_cfg["per_device_batch_size"]
    )
    dtype_name = str(t_cfg.get("dtype", "bfloat16"))
    torch_dtype = getattr(torch, dtype_name)

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_path = local_model_dir or cfg.get("local_model_dir") or cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    option_ids = resolve_option_token_ids(tokenizer)

    all_rows = load_jsonl(train_jsonl)
    prompts = [format_prompt(r["text"], prompt_mode="train") for r in all_rows]
    token_ids = tokenizer(prompts, add_special_tokens=True, truncation=False)["input_ids"]
    lengths = [len(ids) for ids in token_ids]
    selected_rows, actual_tokens = truncate_by_token_budget(all_rows, lengths, token_budget)
    if not selected_rows:
        raise RuntimeError(f"Token budget {token_budget} too small for a single sample.")

    budget_gap = token_budget - actual_tokens
    batches = list(micro_batches(len(selected_rows), eff_bs, micro_bs))
    print(
        f"[train:{group}] Selected {len(selected_rows)}/{len(all_rows)} samples | "
        f"tokens={actual_tokens}/{token_budget} (gap={budget_gap})"
    )

    exp_id = f"{group}_tok{token_budget}_s{seed}"
    (tracker_kind, tracker_mod), tracker_url = _maybe_init_tracker(cfg, exp_id, group)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    lora_config = LoraConfig(
        r=int(l_cfg["r"]),
        lora_alpha=int(l_cfg["alpha"]),
        lora_dropout=float(l_cfg.get("dropout", 0.05)),
        target_modules=list(l_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    device = next(model.parameters()).device

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=float(t_cfg.get("weight_decay", 0.0)),
    )
    num_opt_steps = math.ceil(len(selected_rows) / eff_bs)
    warmup_steps = int(num_opt_steps * float(t_cfg.get("warmup_ratio", 0.05)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, num_opt_steps)

    model.train()
    optimizer.zero_grad()
    t0 = time.perf_counter()
    running_loss = 0.0
    opt_step = 0

    for start, stop, update_size in batches:
        batch = selected_rows[start:stop]
        enc = tokenizer.pad(
            {"input_ids": token_ids[start:stop]},
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device)
        opt_logits = option_logits(model, enc, option_ids)

        # Reorder each row's 4 option logits into canonical order (AL, AH, BL, BH)
        reorder = torch.tensor(
            [_canonical_reorder_indices(r["option_order"]) for r in batch],
            dtype=torch.long,
            device=device,
        )
        canonical_logits = torch.gather(opt_logits, dim=1, index=reorder)
        log_probs = torch.log_softmax(canonical_logits, dim=-1)

        targets = torch.tensor(
            [canonical_target_distribution(r, group) for r in batch],
            dtype=torch.float32,
            device=device,
        )
        # Every sample in the update contributes equally, even in a short final batch.
        loss_sum = -(targets * log_probs).sum()
        (loss_sum / update_size).backward()
        running_loss += loss_sum.item()

        if stop % eff_bs == 0 or stop == len(selected_rows):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            opt_step += 1
            if opt_step % 5 == 0 or opt_step == num_opt_steps:
                avg_l = running_loss / stop
                print(f"[train:{group}] step {opt_step}/{num_opt_steps} | loss={avg_l:.4f}")
                if tracker_kind in ("swanlab", "wandb") and tracker_mod is not None:
                    tracker_mod.log(
                        {"train/loss": avg_l, "train/lr": scheduler.get_last_lr()[0]}, step=opt_step
                    )

    elapsed = max(time.perf_counter() - t0, 1e-6)
    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out_dir))
    tokenizer.save_pretrained(str(adapter_out_dir))

    if tracker_kind in ("swanlab", "wandb") and tracker_mod is not None:
        try:
            tracker_mod.finish()
        except Exception as exc:  # noqa: BLE001 - the adapter was already saved
            print(f"[warn] Could not finish {tracker_kind} ({type(exc).__name__}).")

    stats = {
        "group": group,
        "seed": seed,
        "token_budget": token_budget,
        "actual_tokens": actual_tokens,
        "budget_gap": budget_gap,
        "num_samples": len(selected_rows),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "final_avg_loss": running_loss / len(selected_rows),
        "elapsed_sec": elapsed,
        "tokens_per_sec": actual_tokens / elapsed,
        "tracker_url": tracker_url,
    }
    (adapter_out_dir / "train_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def estimate_total_hours(
    train_tok_per_sec: float,
    infer_samples_per_sec: float,
    num_groups: int = 5,
    token_budget: int = 800000,
    val_samples: int = 1440,
    test_samples: int = 4320,
) -> float:
    """Estimate total runtime hours using the 2-day execution plan formula (30% buffer + 2h setup)."""
    train_sec = (num_groups * token_budget) / max(train_tok_per_sec, 1e-6)
    infer_sec = (val_samples * num_groups + test_samples * (num_groups + 2)) / max(
        infer_samples_per_sec, 1e-6
    )
    return 2.0 + 1.3 * (train_sec + infer_sec) / 3600.0
