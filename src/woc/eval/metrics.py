"""Inference evaluation metrics (D, Brier, KL, delayed-cart update error, Q1 B_excess & L_shortfall)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any

from woc.schema import CANONICAL_STATES

EPS = 1e-9


def joint_squared_error(p: Sequence[float], q: Sequence[float]) -> float:
    """D = sum_h (p(h) - q(h))^2."""
    return sum((float(pi) - float(qi)) ** 2 for pi, qi in zip(p, q))


def brier_score(p: Sequence[float], true_state: str) -> float:
    """Multiclass Brier score against one-hot ground-truth hidden state."""
    idx = CANONICAL_STATES.index(true_state)
    return sum((float(pi) - (1.0 if i == idx else 0.0)) ** 2 for i, pi in enumerate(p))


def kl_divergence(q: Sequence[float], p: Sequence[float]) -> float:
    """KL(q || p) = sum_h q(h) * log(q(h) / max(p(h), eps))."""
    kl = 0.0
    for qi, pi in zip(q, p):
        qf = float(qi)
        pf = max(float(pi), EPS)
        if qf > EPS:
            kl += qf * math.log(qf / pf)
    return kl


def compute_family_inference_metrics(
    samples: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Sequence[float]],
) -> tuple[dict[int, dict[str, float]], dict[str, float], list[dict[str, Any]]]:
    """Aggregate inference metrics to family level (never treating same-family prefixes as independent).

    Returns:
      - family_metrics: {family_id: {D, brier, kl, update_err, ...}}
      - overall_summary: macro mean across families + Q1 diagnostic counts & means
      - updates_rows: per-(family, true_state) delayed-cart step-2 -> step-3 update trace
    """
    fam_d: dict[int, list[float]] = defaultdict(list)
    fam_brier: dict[int, list[float]] = defaultdict(list)
    fam_kl: dict[int, list[float]] = defaultdict(list)
    fam_update: dict[int, list[float]] = defaultdict(list)

    diag_b_excess: list[float] = []
    diag_l_shortfall: list[float] = []

    ids = {str(row["sample_id"]) for row in samples}
    if not ids or len(ids) != len(samples):
        raise ValueError("Expected nonempty samples with unique sample_id values.")
    if ids != preds_by_id.keys():
        missing = sorted(ids - preds_by_id.keys())
        extra = sorted(preds_by_id.keys() - ids)
        raise ValueError(f"Prediction ID mismatch: missing={missing[:3]}, extra={extra[:3]}")

    by_key: dict[tuple[int, str, str, int], Mapping[str, Any]] = {}
    for row in samples:
        sid = str(row["sample_id"])
        p = preds_by_id[sid]
        q = row["q_ref"]
        fid = int(row["family_id"])
        fam_d[fid].append(joint_squared_error(p, q))
        fam_brier[fid].append(brier_score(p, str(row["true_state"])))
        fam_kl[fid].append(kl_divergence(q, p))

        key = (fid, str(row["true_state"]), str(row["cart_timing"]), int(row["step"]))
        if key in by_key:
            raise ValueError(f"Duplicate evaluation prefix: {key}")
        by_key[key] = row

        # Q1 diagnostic subset: true AL, closer to B than A, no cart yet (step 2 none branch)
        meta = row.get("meta", {})
        if (
            row["true_state"] == "AL"
            and meta.get("diagnostic_al_near_b")
            and row["cart_timing"] == "none"
            and int(row["step"]) == 2
        ):
            p_b = float(p[2]) + float(p[3])
            q_b = float(q[2]) + float(q[3])
            p_l = float(p[0]) + float(p[2])
            q_l = float(q[0]) + float(q[2])
            diag_b_excess.append(p_b - q_b)
            diag_l_shortfall.append(q_l - p_l)

    # Delayed-cart update error: compare predicted shift (p3 - p2) vs reference shift (q3 - q2)
    updates_rows: list[dict[str, Any]] = []
    families = sorted(fam_d.keys())
    for fid in families:
        for st in CANONICAL_STATES:
            k2 = (fid, st, "delayed", 2)
            k3 = (fid, st, "delayed", 3)
            if k2 in by_key and k3 in by_key:
                r2, r3 = by_key[k2], by_key[k3]
                p2 = preds_by_id[str(r2["sample_id"])]
                p3 = preds_by_id[str(r3["sample_id"])]
                q2 = r2["q_ref"]
                q3 = r3["q_ref"]
                upd_err = sum(
                    ((float(p3[i]) - float(p2[i])) - (float(q3[i]) - float(q2[i]))) ** 2
                    for i in range(4)
                )
                fam_update[fid].append(upd_err)
                updates_rows.append(
                    {
                        "family_id": fid,
                        "true_state": st,
                        "p2_pref_A": float(p2[0]) + float(p2[1]),
                        "p3_pref_A": float(p3[0]) + float(p3[1]),
                        "q2_pref_A": float(q2[0]) + float(q2[1]),
                        "q3_pref_A": float(q3[0]) + float(q3[1]),
                        "update_err": upd_err,
                        "step2_text": r2["text"],
                        "step3_text": r3["text"],
                    }
                )

    family_metrics: dict[int, dict[str, float]] = {}
    for fid in families:
        family_metrics[fid] = {
            "D": sum(fam_d[fid]) / len(fam_d[fid]),
            "brier": sum(fam_brier[fid]) / len(fam_brier[fid]),
            "kl": sum(fam_kl[fid]) / len(fam_kl[fid]),
            "update_err": (
                sum(fam_update[fid]) / len(fam_update[fid]) if fam_update[fid] else float("nan")
            ),
        }

    n_fam = max(1, len(families))
    upd_vals = [
        family_metrics[f]["update_err"]
        for f in families
        if not math.isnan(family_metrics[f]["update_err"])
    ]
    overall = {
        "n_families": float(len(families)),
        "D": sum(family_metrics[f]["D"] for f in families) / n_fam,
        "brier": sum(family_metrics[f]["brier"] for f in families) / n_fam,
        "kl": sum(family_metrics[f]["kl"] for f in families) / n_fam,
        "update_err": sum(upd_vals) / len(upd_vals) if upd_vals else float("nan"),
        "diag_n": float(len(diag_b_excess)),
        "B_excess": sum(diag_b_excess) / len(diag_b_excess) if diag_b_excess else float("nan"),
        "L_shortfall": sum(diag_l_shortfall) / len(diag_l_shortfall)
        if diag_l_shortfall
        else float("nan"),
    }
    return family_metrics, overall, updates_rows


def summarize_updates(policy: str, updates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One delayed pair per family and state. Average before rounding for display."""
    rows = []
    for state in CANONICAL_STATES:
        pairs = [u for u in updates if u["true_state"] == state]
        if pairs:
            means = {
                key: fmean(u[key] for u in pairs)
                for key in ("p2_pref_A", "p3_pref_A", "q2_pref_A", "q3_pref_A", "update_err")
            }
            rows.append({"policy": policy, "true_state": state, "n_families": len(pairs), **means})
    return rows


def failure_reason(episode: Mapping[str, Any]) -> str:
    """Classify observable outcomes, without inferring an unobserved intent or cause."""
    if episode["success"]:
        return ""
    if episode["wrong_help"]:
        return "wrong_help"
    if episode["picked_box"] == "TIMEOUT":
        return "timeout"
    return "wrong_pick_after_offer" if episode["offered_cart"] else "wrong_pick_no_offer"


def _shannon_entropy(probs: Sequence[float]) -> float:
    ent = 0.0
    for val in probs:
        p = float(val)
        if p > EPS:
            ent -= p * math.log(p)
    return ent


def compute_q1_diagnostic_by_family(
    samples: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Sequence[float]],
) -> tuple[dict[int, float], dict[int, float]]:
    """Aggregate Q1 B_excess and L_shortfall to family level on the diagnostic AL-near-B subset."""
    b_by_fam: dict[int, list[float]] = defaultdict(list)
    l_by_fam: dict[int, list[float]] = defaultdict(list)
    for row in samples:
        meta = row.get("meta", {})
        if (
            row["true_state"] == "AL"
            and meta.get("diagnostic_al_near_b")
            and row["cart_timing"] == "none"
            and int(row["step"]) == 2
        ):
            sid = str(row["sample_id"])
            if sid not in preds_by_id:
                continue
            p = preds_by_id[sid]
            q = row["q_ref"]
            fid = int(row["family_id"])
            b_by_fam[fid].append((float(p[2]) + float(p[3])) - (float(q[2]) + float(q[3])))
            l_by_fam[fid].append((float(q[0]) + float(q[2])) - (float(p[0]) + float(p[2])))
    return (
        {fid: fmean(vals) for fid, vals in sorted(b_by_fam.items())},
        {fid: fmean(vals) for fid, vals in sorted(l_by_fam.items())},
    )


def compute_timing_step_breakdown(
    policy: str,
    samples: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Sequence[float]],
) -> list[dict[str, Any]]:
    """Family-macro breakdown of D, Brier, and KL across (cart_timing, step)."""
    grouped: dict[tuple[str, int], dict[int, list[tuple[float, float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in samples:
        sid = str(row["sample_id"])
        if sid not in preds_by_id:
            continue
        p = preds_by_id[sid]
        q = row["q_ref"]
        fid = int(row["family_id"])
        key = (str(row["cart_timing"]), int(row["step"]))
        grouped[key][fid].append(
            (
                joint_squared_error(p, q),
                brier_score(p, str(row["true_state"])),
                kl_divergence(q, p),
            )
        )

    rows: list[dict[str, Any]] = []
    for timing in ("none", "start", "delayed"):
        for step in (1, 2, 3):
            by_fam = grouped.get((timing, step))
            if not by_fam:
                continue
            fids = sorted(by_fam)
            d_fam = [fmean(v[0] for v in by_fam[f]) for f in fids]
            b_fam = [fmean(v[1] for v in by_fam[f]) for f in fids]
            k_fam = [fmean(v[2] for v in by_fam[f]) for f in fids]
            rows.append(
                {
                    "policy": policy,
                    "cart_timing": timing,
                    "step": step,
                    "n_families": len(fids),
                    "D": fmean(d_fam),
                    "brier": fmean(b_fam),
                    "kl": fmean(k_fam),
                }
            )
    return rows


def compute_calibration_summary(
    policy: str,
    samples: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Sequence[float]],
    *,
    n_bins: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute top-1 multiclass ECE, accuracy, confidence, and entropy gap vs q_ref."""
    if n_bins <= 0:
        raise ValueError("n_bins must be positive.")

    bin_confs: list[list[float]] = [[] for _ in range(n_bins)]
    bin_accs: list[list[float]] = [[] for _ in range(n_bins)]
    all_confs: list[float] = []
    all_accs: list[float] = []
    pred_ents: list[float] = []
    ref_ents: list[float] = []

    for row in samples:
        sid = str(row["sample_id"])
        if sid not in preds_by_id:
            continue
        p = [float(x) for x in preds_by_id[sid]]
        q = [float(x) for x in row["q_ref"]]
        true_idx = CANONICAL_STATES.index(str(row["true_state"]))
        pred_idx = max(range(len(p)), key=lambda i: p[i])
        conf = p[pred_idx]
        acc = 1.0 if pred_idx == true_idx else 0.0

        b_idx = min(n_bins - 1, max(0, int(conf * n_bins)))
        bin_confs[b_idx].append(conf)
        bin_accs[b_idx].append(acc)
        all_confs.append(conf)
        all_accs.append(acc)
        pred_ents.append(_shannon_entropy(p))
        ref_ents.append(_shannon_entropy(q))

    n_total = len(all_confs)
    ece = 0.0
    bin_rows: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo = idx / n_bins
        hi = (idx + 1) / n_bins
        cnt = len(bin_confs[idx])
        if cnt > 0:
            m_conf = fmean(bin_confs[idx])
            m_acc = fmean(bin_accs[idx])
            gap = m_conf - m_acc
            ece += (cnt / n_total) * abs(gap)
        else:
            m_conf = float("nan")
            m_acc = float("nan")
            gap = float("nan")
        bin_rows.append(
            {
                "policy": policy,
                "bin_idx": idx,
                "bin_low": round(lo, 4),
                "bin_high": round(hi, 4),
                "count": cnt,
                "mean_conf": m_conf,
                "accuracy": m_acc,
                "gap": gap,
            }
        )

    mean_ent = fmean(pred_ents) if pred_ents else float("nan")
    ref_ent = fmean(ref_ents) if ref_ents else float("nan")
    summary = {
        "policy": policy,
        "n_samples": n_total,
        "ece": ece if n_total else float("nan"),
        "accuracy": fmean(all_accs) if all_accs else float("nan"),
        "mean_max_prob": fmean(all_confs) if all_confs else float("nan"),
        "mean_entropy": mean_ent,
        "ref_mean_entropy": ref_ent,
        "entropy_gap": (mean_ent - ref_ent) if n_total else float("nan"),
    }
    return summary, bin_rows


def _binary_kl(q1: float, p1: float) -> float:
    """Binary KL(q || p) for Bernoulli distributions (q1, 1-q1) and (p1, 1-p1)."""
    return kl_divergence((q1, 1.0 - q1), (p1, 1.0 - p1))


def _mutual_information_gc(probs: Sequence[float]) -> float:
    """Mutual information I(G; C) = H(G) + H(C) - H(G, C) in nats for (AL, AH, BL, BH)."""
    p_a = float(probs[0]) + float(probs[1])
    p_l = float(probs[0]) + float(probs[2])
    h_g = _shannon_entropy((p_a, 1.0 - p_a))
    h_c = _shannon_entropy((p_l, 1.0 - p_l))
    h_gc = _shannon_entropy(probs)
    return max(0.0, h_g + h_c - h_gc)


def compute_marginal_decomposition(
    policy: str,
    samples: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """Decompose joint inference error and KL into Goal marginal, Capability marginal, and coupling.

    Macro-averaged across families so multiple prefixes per family are never treated as independent.
    Satisfies the exact KL chain-rule identities:
      KL(q(G,C) || p(G,C)) = KL(q(G) || p(G)) + E_{q(G)}[KL(q(C|G) || p(C|G))]
                           = KL(q(C) || p(C)) + E_{q(C)}[KL(q(G|C) || p(G|C))].
    """
    by_fam: dict[int, list[tuple[float, ...]]] = defaultdict(list)
    for row in samples:
        sid = str(row["sample_id"])
        if sid not in preds_by_id:
            continue
        p = [float(x) for x in preds_by_id[sid]]
        q = [float(x) for x in row["q_ref"]]
        fid = int(row["family_id"])

        p_a, q_a = p[0] + p[1], q[0] + q[1]
        p_l, q_l = p[0] + p[2], q[0] + q[2]

        d_joint = joint_squared_error(p, q)
        d_goal = 2.0 * (p_a - q_a) ** 2
        d_cap = 2.0 * (p_l - q_l) ** 2

        kl_joint = kl_divergence(q, p)
        kl_goal = _binary_kl(q_a, p_a)
        kl_cap = _binary_kl(q_l, p_l)
        kl_cap_given_goal = max(0.0, kl_joint - kl_goal)
        kl_goal_given_cap = max(0.0, kl_joint - kl_cap)

        mi_pred = _mutual_information_gc(p)
        mi_ref = _mutual_information_gc(q)
        by_fam[fid].append(
            (
                d_joint,
                d_goal,
                d_cap,
                kl_joint,
                kl_goal,
                kl_cap,
                kl_cap_given_goal,
                kl_goal_given_cap,
                mi_pred,
                mi_ref,
            )
        )

    fids = sorted(by_fam)
    if not fids:
        return {
            "policy": policy,
            "n_families": 0,
            "D_joint": float("nan"),
            "D_goal": float("nan"),
            "D_cap": float("nan"),
            "kl_joint": float("nan"),
            "kl_goal": float("nan"),
            "kl_cap": float("nan"),
            "kl_cap_given_goal": float("nan"),
            "kl_goal_given_cap": float("nan"),
            "mi_pred": float("nan"),
            "mi_ref": float("nan"),
            "mi_gap": float("nan"),
        }

    cols = [
        "D_joint",
        "D_goal",
        "D_cap",
        "kl_joint",
        "kl_goal",
        "kl_cap",
        "kl_cap_given_goal",
        "kl_goal_given_cap",
        "mi_pred",
        "mi_ref",
    ]
    summary: dict[str, Any] = {"policy": policy, "n_families": len(fids)}
    for idx, col in enumerate(cols):
        summary[col] = fmean(fmean(rec[idx] for rec in by_fam[f]) for f in fids)
    summary["mi_gap"] = summary["mi_pred"] - summary["mi_ref"]
    return summary


def compute_position_bias_summary(
    policy: str,
    samples: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """Audit MCQ option-position bias (Zheng et al., ICLR 2024) across displayed slots 1..4."""
    fam_pred_slots: dict[int, list[list[float]]] = defaultdict(list)
    fam_ref_slots: dict[int, list[list[float]]] = defaultdict(list)
    fam_top1_slots: dict[int, list[list[float]]] = defaultdict(list)
    n_samples = 0

    for row in samples:
        sid = str(row["sample_id"])
        order = row.get("option_order")
        if sid not in preds_by_id or not order or len(order) != 4:
            continue
        p = [float(x) for x in preds_by_id[sid]]
        q = [float(x) for x in row["q_ref"]]
        fid = int(row["family_id"])
        idxs = [CANONICAL_STATES.index(str(s)) for s in order]
        p_slots = [p[i] for i in idxs]
        q_slots = [q[i] for i in idxs]
        # Taking the first maximum would introduce a preference for earlier slots.
        peak = max(p_slots)
        share = 1.0 / p_slots.count(peak)
        top_vec = [share if value == peak else 0.0 for value in p_slots]

        fam_pred_slots[fid].append(p_slots)
        fam_ref_slots[fid].append(q_slots)
        fam_top1_slots[fid].append(top_vec)
        n_samples += 1

    fids = sorted(fam_pred_slots)
    if not fids:
        return {
            "policy": policy,
            "n_families": 0,
            "n_samples": 0,
            "slot_1_mean": float("nan"),
            "slot_2_mean": float("nan"),
            "slot_3_mean": float("nan"),
            "slot_4_mean": float("nan"),
            "ref_slot_1_mean": float("nan"),
            "ref_slot_2_mean": float("nan"),
            "ref_slot_3_mean": float("nan"),
            "ref_slot_4_mean": float("nan"),
            "position_tv_bias": float("nan"),
            "top1_slot_1_rate": float("nan"),
            "top1_slot_2_rate": float("nan"),
            "top1_slot_3_rate": float("nan"),
            "top1_slot_4_rate": float("nan"),
            "top1_tv_bias": float("nan"),
        }

    p_means = [fmean(fmean(r[k] for r in fam_pred_slots[f]) for f in fids) for k in range(4)]
    q_means = [fmean(fmean(r[k] for r in fam_ref_slots[f]) for f in fids) for k in range(4)]
    t_means = [fmean(fmean(r[k] for r in fam_top1_slots[f]) for f in fids) for k in range(4)]
    pos_tv = 0.5 * sum(abs(p_means[k] - q_means[k]) for k in range(4))
    top1_tv = 0.5 * sum(abs(t_means[k] - 0.25) for k in range(4))
    return {
        "policy": policy,
        "n_families": len(fids),
        "n_samples": n_samples,
        "slot_1_mean": p_means[0],
        "slot_2_mean": p_means[1],
        "slot_3_mean": p_means[2],
        "slot_4_mean": p_means[3],
        "ref_slot_1_mean": q_means[0],
        "ref_slot_2_mean": q_means[1],
        "ref_slot_3_mean": q_means[2],
        "ref_slot_4_mean": q_means[3],
        "position_tv_bias": pos_tv,
        "top1_slot_1_rate": t_means[0],
        "top1_slot_2_rate": t_means[1],
        "top1_slot_3_rate": t_means[2],
        "top1_slot_4_rate": t_means[3],
        "top1_tv_bias": top1_tv,
    }


def compute_delayed_flip_by_family(
    samples: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Sequence[float]],
) -> dict[str, dict[int, dict[str, float]]]:
    """Per-state, per-family signed belief shifts (step 3 - step 2) under delayed cart delivery."""
    by_key: dict[tuple[int, str, int], Mapping[str, Any]] = {}
    for row in samples:
        if str(row["cart_timing"]) != "delayed":
            continue
        step = int(row["step"])
        if step not in (2, 3):
            continue
        sid = str(row["sample_id"])
        if sid not in preds_by_id:
            continue
        by_key[(int(row["family_id"]), str(row["true_state"]), step)] = row

    out: dict[str, dict[int, dict[str, float]]] = {st: {} for st in CANONICAL_STATES}
    families = sorted({k[0] for k in by_key})
    for fid in families:
        for st in CANONICAL_STATES:
            r2 = by_key.get((fid, st, 2))
            r3 = by_key.get((fid, st, 3))
            if r2 is None or r3 is None:
                continue
            p2 = [float(x) for x in preds_by_id[str(r2["sample_id"])]]
            p3 = [float(x) for x in preds_by_id[str(r3["sample_id"])]]
            q2 = [float(x) for x in r2["q_ref"]]
            q3 = [float(x) for x in r3["q_ref"]]

            dp_a = (p3[0] + p3[1]) - (p2[0] + p2[1])
            dq_a = (q3[0] + q3[1]) - (q2[0] + q2[1])
            dp_al = p3[0] - p2[0]
            dq_al = q3[0] - q2[0]
            out[st][fid] = {
                "delta_p_pref_A": dp_a,
                "delta_q_pref_A": dq_a,
                "shift_err_pref_A": dp_a - dq_a,
                "delta_p_AL": dp_al,
                "delta_q_AL": dq_al,
                "shift_err_AL": dp_al - dq_al,
            }
    return out
