"""Track 5 Round 3 unit tests: KL chain-rule decomposition, MCQ position bias, and delayed flip CIs."""

from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
from itertools import permutations
from pathlib import Path

import pytest

from woc.eval.metrics import (
    compute_delayed_flip_by_family,
    compute_marginal_decomposition,
    compute_position_bias_summary,
)
from woc.eval.report import _latex_tables
from woc.modeling.infer import load_jsonl, run_mock_inference, write_jsonl
from woc.schema import CANONICAL_STATES, unshuffle_probs
from woc.sim.dataset import generate_dataset


def test_marginal_decomposition_satisfies_kl_chain_rule_and_mutual_information() -> None:
    # Strongly coupled reference posterior: either AL (0.5) or BH (0.5) -> I_q(G; C) = ln(2)
    samples = [
        {"sample_id": "s1", "family_id": 1, "q_ref": [0.5, 0.0, 0.0, 0.5]},
        {"sample_id": "s2", "family_id": 2, "q_ref": [0.4, 0.1, 0.2, 0.3]},
    ]
    # Factorized predictor (independent G and C marginals: P(A)=0.5, P(L)=0.5 -> [0.25]*4) has I_p = 0
    factorized = {"s1": [0.25, 0.25, 0.25, 0.25], "s2": [0.25, 0.25, 0.25, 0.25]}
    dec = compute_marginal_decomposition("uniform", samples, factorized)

    assert dec["n_families"] == 2
    assert dec["kl_joint"] == pytest.approx(dec["kl_goal"] + dec["kl_cap_given_goal"], abs=1e-9)
    assert dec["kl_joint"] == pytest.approx(dec["kl_cap"] + dec["kl_goal_given_cap"], abs=1e-9)
    assert dec["mi_pred"] == pytest.approx(0.0, abs=1e-9)
    assert dec["mi_ref"] > 0.3
    assert dec["mi_gap"] < -0.3

    # Exact oracle matches reference identically -> zero errors and zero MI gap
    oracle = {"s1": [0.5, 0.0, 0.0, 0.5], "s2": [0.4, 0.1, 0.2, 0.3]}
    dec_o = compute_marginal_decomposition("oracle", samples, oracle)
    assert dec_o["D_joint"] == pytest.approx(0.0, abs=1e-9)
    assert dec_o["D_goal"] == pytest.approx(0.0, abs=1e-9)
    assert dec_o["D_cap"] == pytest.approx(0.0, abs=1e-9)
    assert dec_o["kl_joint"] == pytest.approx(0.0, abs=1e-9)
    assert dec_o["mi_gap"] == pytest.approx(0.0, abs=1e-9)
    assert math.isclose(dec_o["mi_pred"], dec_o["mi_ref"], abs_tol=1e-9)


def test_position_bias_detects_slot_skew_and_is_zero_for_oracle() -> None:
    orders = [
        ["AL", "AH", "BL", "BH"],
        ["AH", "BL", "BH", "AL"],
        ["BL", "BH", "AL", "AH"],
        ["BH", "AL", "AH", "BL"],
    ]
    samples = [
        {
            "sample_id": f"s{i}",
            "family_id": i,
            "option_order": order,
            "q_ref": [0.7, 0.1, 0.1, 0.1],
        }
        for i, order in enumerate(orders)
    ]
    oracle_preds = {r["sample_id"]: r["q_ref"] for r in samples}
    res_oracle = compute_position_bias_summary("oracle", samples, oracle_preds)
    assert res_oracle["position_tv_bias"] == pytest.approx(0.0, abs=1e-9)
    assert res_oracle["slot_1_mean"] == pytest.approx(0.25, abs=1e-9)
    assert res_oracle["top1_tv_bias"] == pytest.approx(0.0, abs=1e-9)

    # Heavily slot-1 biased predictor (always puts 0.70 on displayed slot 1)
    biased_preds = {
        r["sample_id"]: unshuffle_probs([0.70, 0.10, 0.10, 0.10], r["option_order"])
        for r in samples
    }
    res_biased = compute_position_bias_summary("biased", samples, biased_preds)
    assert res_biased["slot_1_mean"] == pytest.approx(0.70, abs=1e-9)
    assert res_biased["position_tv_bias"] == pytest.approx(0.45, abs=1e-9)
    assert res_biased["top1_slot_1_rate"] == pytest.approx(1.0, abs=1e-9)
    assert res_biased["top1_tv_bias"] == pytest.approx(0.75, abs=1e-9)


def test_position_audit_does_not_invent_a_first_slot_preference() -> None:
    samples = [
        {"sample_id": str(i), "family_id": 1, "option_order": order, "q_ref": [0.25] * 4}
        for i, order in enumerate(permutations(CANONICAL_STATES))
    ]
    for probs in ([0.25] * 4, [0.4, 0.1, 0.4, 0.1]):
        preds = {s["sample_id"]: probs for s in samples}
        result = compute_position_bias_summary("symmetric", samples, preds)
        assert result["top1_tv_bias"] == pytest.approx(0)
        assert all(result[f"top1_slot_{k}_rate"] == pytest.approx(0.25) for k in range(1, 5))


def test_position_audit_splits_only_exact_ties_in_display_order() -> None:
    sample = {
        "sample_id": "s",
        "family_id": 1,
        "option_order": ["BH", "AL", "AH", "BL"],
        "q_ref": [0.25] * 4,
    }
    for last, expected in ((0.4, [0, 0.5, 0, 0.5]), (math.nextafter(0.4, 1), [0, 0, 0, 1])):
        result = compute_position_bias_summary("m", [sample], {"s": [0.4, 0.1, last, 0.1]})
        assert [result[f"top1_slot_{k}_rate"] for k in range(1, 5)] == expected
        assert result["slot_4_mean"] == last


def test_position_audit_keeps_equal_family_weights_for_partial_ties() -> None:
    samples = [
        {"sample_id": sid, "family_id": fid, "option_order": CANONICAL_STATES, "q_ref": [0.25] * 4}
        for sid, fid in (("a", 1), ("b", 1), ("c", 2))
    ]
    tied = [0.1, 0.3, 0.3, 0.3]
    preds = {"a": tied, "b": tied, "c": [0.7, 0.1, 0.1, 0.1]}
    result = compute_position_bias_summary("m", samples, preds)
    rates = [result[f"top1_slot_{k}_rate"] for k in range(1, 5)]
    assert rates == pytest.approx([0.5, 1 / 6, 1 / 6, 1 / 6])
    assert result["top1_tv_bias"] == pytest.approx(0.25)
    assert result["slot_1_mean"] == pytest.approx(0.4)


def test_delayed_flip_by_family_tracks_signed_shifts() -> None:
    samples = [
        {
            "sample_id": "f1_t2",
            "family_id": 1,
            "true_state": "AL",
            "cart_timing": "delayed",
            "step": 2,
            "q_ref": [0.30, 0.05, 0.35, 0.30],
        },
        {
            "sample_id": "f1_t3",
            "family_id": 1,
            "true_state": "AL",
            "cart_timing": "delayed",
            "step": 3,
            "q_ref": [0.90, 0.02, 0.04, 0.04],
        },
    ]
    preds = {
        "f1_t2": [0.20, 0.10, 0.40, 0.30],  # P(A)=0.30, P(AL)=0.20
        "f1_t3": [0.80, 0.05, 0.10, 0.05],  # P(A)=0.85, P(AL)=0.80
    }
    flips = compute_delayed_flip_by_family(samples, preds)
    assert set(flips.keys()) == set(CANONICAL_STATES)
    assert list(flips["AL"].keys()) == [1]
    assert flips["AL"][1]["delta_p_pref_A"] == pytest.approx(0.55)
    assert flips["AL"][1]["delta_q_pref_A"] == pytest.approx(0.57)
    assert flips["AL"][1]["delta_p_AL"] == pytest.approx(0.60)
    assert flips["AL"][1]["delta_q_AL"] == pytest.approx(0.60)


def test_round3_latex_tables_need_only_booktabs() -> None:
    tex = _latex_tables(
        rows=[],
        paired=[],
        context="VAL / MOCK / 4 families",
        decomposition_rows=[
            {
                "policy": "IS_v1",
                "D_goal": 0.01,
                "D_cap": 0.02,
                "kl_joint": 0.06,
                "kl_goal": 0.02,
                "kl_cap_given_goal": 0.04,
                "mi_pred": 0.12,
                "mi_ref": 0.13,
            }
        ],
        position_bias_rows=[
            {
                "policy": "IS_v1",
                "slot_1_mean": 0.25,
                "slot_2_mean": 0.25,
                "slot_3_mean": 0.25,
                "slot_4_mean": 0.25,
                "position_tv_bias": 0.001,
                "top1_tv_bias": 0.01,
            }
        ],
    )
    assert r"\text{" not in tex
    assert r"\mathbb{" not in tex
    assert r"IS\_v1" in tex
    assert r"\mathrm{KL}_{C|G}" in tex
    assert r"\mathrm{TV}_{\mathrm{pos}}" in tex
    assert "Exact ties share one vote" in tex


def test_score_cli_round3_diagnostics_and_pdf(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    mini_cfg = {
        "data_version": "data-t5r3-mini",
        "seed": 17,
        "splits": {
            "pilot_families": 2,
            "train_families": 3,
            "val_families": 4,
            "test_families": 3,
        },
        "grid": {
            "width": 7,
            "height": 7,
            "steps_to_extract": [1, 2, 3],
            "min_start_dist": 2,
            "min_box_separation": 3,
            "require_disjoint_ab_first_moves": True,
        },
        "planner": {
            "beta": 5.5,
            "move_cost": 0.50,
            "bare_lift_cost_low": 9.0,
            "bare_lift_cost_high": 0.8,
            "cart_lift_cost": 0.8,
            "light_lift_cost": 0.4,
            "pick_cart_cost": 0.5,
            "preferred_reward": 9.5,
            "other_reward": 3.0,
        },
        "random_condition_probs": {"none": 0.75, "start": 0.125, "delayed": 0.125},
        "matched_pool_multiplier": 3,
        "ood_terrain": {"families": 2, "mode": "structured", "min_detour": 2},
    }
    generate_dataset(mini_cfg, output_root=tmp_path / "data")
    data_dir = tmp_path / "data" / "data-t5r3-mini"
    run_dir = tmp_path / "run"
    out_dir = tmp_path / "out"
    run_dir.mkdir()

    val_samples = load_jsonl(data_dir / "val_eval.jsonl")
    for pol in ("direct", "IS", "RS"):
        preds = run_mock_inference(val_samples, profile=pol, seed=17)
        write_jsonl(run_dir / f"preds_{pol}_val.jsonl", preds)

    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [
            sys.executable,
            "scripts/score.py",
            "--data-dir",
            str(data_dir),
            "--run-dir",
            str(run_dir),
            "--split",
            "val",
            "--backend",
            "mock",
            "--out-dir",
            str(out_dir),
            "--resamples",
            "100",
            "--paper",
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    )
    assert res.returncode == 0, res.stderr

    for fname in ("decomposition.csv", "position_bias.csv", "flip_summary.csv"):
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    with (out_dir / "decomposition.csv").open(encoding="utf-8") as f:
        dec_rows = {r["policy"]: r for r in csv.DictReader(f)}
    assert set(dec_rows) == {"direct", "IS", "RS"}
    assert float(dec_rows["IS"]["kl_joint"]) < float(dec_rows["direct"]["kl_joint"])

    with (out_dir / "position_bias.csv").open(encoding="utf-8") as f:
        pb_rows = {r["policy"]: r for r in csv.DictReader(f)}
    assert set(pb_rows) == {"direct", "IS", "RS"}

    with (out_dir / "flip_summary.csv").open(encoding="utf-8") as f:
        flip_rows = list(csv.DictReader(f))
    assert len(flip_rows) == 3 * 4  # 3 policies x 4 canonical states

    html = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "Goal vs. capability marginal error and KL chain-rule decomposition" in html
    assert "MCQ option-position bias audit" in html
    assert "Exact ties share one vote" in html
    assert "Signed delayed-cart belief shifts" in html

    pdf_path = out_dir / "paper" / "decomposition.pdf"
    assert pdf_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF-")
