"""4-option single-token logit inference (real Qwen3-4B + LoRA on GPU, plus CPU mock backend)."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from woc.modeling.prompts import OPTION_TOKENS, format_prompt
from woc.schema import CANONICAL_STATES, unshuffle_probs, validate_prediction_record


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _softmax(vals: Sequence[float]) -> list[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps)
    return [e / s for e in exps]


def run_mock_inference(
    samples: Sequence[dict[str, Any]],
    *,
    profile: str = "direct",
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Deterministic CPU mock predictor for zero-cost pipeline testing before renting a GPU.

    Profiles simulate realistic qualitative behavior so teammates can verify scoring & report UI:
      - direct: strong capability->preference bias (confuses AL with BL/BH)
      - multi: moderate bias
      - IS: closely calibrated to q_ref
      - MS / RS / IH / RH: progressively noisier or overconfident approximations
    """
    rng = random.Random(seed + sum(ord(c) for c in profile))
    preds: list[dict[str, Any]] = []

    for row in samples:
        q = [float(x) for x in row["q_ref"]]
        # Start from log(q) with small epsilon
        logits = [math.log(max(x, 1e-4)) for x in q]

        if profile == "direct":
            # Confuses moving toward B with preferring B (B_excess > 0, L_shortfall > 0)
            logits[0] -= 0.9  # AL underpredicted
            logits[2] += 0.35
            logits[3] += 0.85
            noise = 0.35
        elif profile == "multi":
            logits[0] -= 0.45
            logits[3] += 0.40
            noise = 0.28
        elif profile == "IS":
            noise = 0.12
        elif profile == "MS":
            noise = 0.22
        elif profile == "RS":
            logits[0] -= 0.20
            noise = 0.28
        elif profile == "IH":
            # Hard targets -> sharper/overconfident logits
            logits = [v * 1.45 for v in logits]
            noise = 0.22
        elif profile == "RH":
            logits = [v * 1.55 for v in logits]
            logits[0] -= 0.25
            noise = 0.30
        else:
            noise = 0.25

        noisy_canonical = [v + rng.gauss(0.0, noise) for v in logits]
        # Round-trip through option_order -> unshuffle_probs to exercise the exact contract path
        canonical_map = dict(zip(CANONICAL_STATES, noisy_canonical))
        option_logits = [canonical_map[s] for s in row["option_order"]]
        option_probs = _softmax(option_logits)
        canonical_probs = unshuffle_probs(option_probs, row["option_order"])

        pred = {
            "sample_id": row["sample_id"],
            "family_id": int(row["family_id"]),
            "cart_timing": row["cart_timing"],
            "step": int(row["step"]),
            "probs": [round(p, 8) for p in canonical_probs],
        }
        s = sum(pred["probs"])
        pred["probs"] = [p / s for p in pred["probs"]]
        validate_prediction_record(pred)
        preds.append(pred)
    return preds


def resolve_option_token_ids(tokenizer: Any) -> list[int]:
    """Return single-token IDs for ('1', '2', '3', '4') and verify each encodes to 1 token."""
    ids: list[int] = []
    for tok in OPTION_TOKENS:
        encoded = tokenizer.encode(tok, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(
                f"Option token {tok!r} encoded to {len(encoded)} tokens ({encoded}); expected 1."
            )
        ids.append(int(encoded[0]))
    return ids


def option_logits(model: Any, inputs: Mapping[str, Any], option_ids: Sequence[int]) -> Any:
    """Read four option logits at the last non-padding token of a left-padded batch."""
    # Qwen3 can project just the last hidden state to the vocabulary.
    kwargs = {"logits_to_keep": 1} if model.config.model_type == "qwen3" else {}
    output = model(**inputs, use_cache=False, **kwargs)
    return output.logits[:, -1, list(option_ids)].float()


def predict_unique_texts(
    samples: Sequence[dict[str, Any]],
    batch_size: int,
    predict_batch: Callable[[list[str]], list[list[float]]],
) -> tuple[list[dict[str, Any]], int]:
    """Share a forward pass for equal visible texts, retaining every sample in input order."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    texts = list(dict.fromkeys(r["text"] for r in samples))
    by_text: dict[str, list[float]] = {}
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        by_text.update(zip(batch, predict_batch(batch), strict=True))

    # Each row owns its own mapping from option positions to canonical states.
    preds: list[dict[str, Any]] = []
    for row in samples:
        pred = {
            "sample_id": row["sample_id"],
            "family_id": int(row["family_id"]),
            "cart_timing": row["cart_timing"],
            "step": int(row["step"]),
            "probs": unshuffle_probs(by_text[row["text"]], row["option_order"]),
        }
        validate_prediction_record(pred)
        preds.append(pred)
    return preds, len(texts)


def run_hf_inference(
    samples: Sequence[dict[str, Any]],
    *,
    model_path: str,
    adapter_path: str | None = None,
    prompt_mode: str = "train",
    batch_size: int = 8,
    dtype_name: str = "bfloat16",
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run batched 4-option single-token logit inference on GPU with Qwen3-4B (+ optional LoRA)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    option_ids = resolve_option_token_ids(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    device = next(model.parameters()).device

    def predict_batch(batch: list[str]) -> list[list[float]]:
        prompts = [format_prompt(text, prompt_mode=prompt_mode) for text in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        logits = option_logits(model, enc, option_ids)
        return torch.softmax(logits, dim=-1).cpu().tolist()

    t0 = time.perf_counter()
    with torch.inference_mode():
        preds, unique_prompts = predict_unique_texts(samples, batch_size, predict_batch)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    stats = {
        "num_samples": float(len(samples)),
        "unique_prompts": float(unique_prompts),
        "elapsed_sec": elapsed,
        "samples_per_sec": len(samples) / elapsed,
    }
    return preds, stats
