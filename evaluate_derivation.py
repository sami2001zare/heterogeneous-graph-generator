#!/usr/bin/env python3
"""Compare our structural reentrancy derivation against Slither's weak
labels (and the folder-level ground truth of a labelled corpus).

Agreement metrics (GT-free):
  victims*  = functions with a derived CAN_REENTER outgoing edge
  slither   = functions Slither's reentrancy detectors flag
  TP/FP/FN  = set comparison of ours vs slither (ours = "predicted")

Run: python evaluate_derivation.py <target.sol> [<target.sol> ...]
Outputs a per-target JSON report next to the first target.
"""
from __future__ import annotations

import json
import os
import sys

import compat  # noqa: F401  (torch_geometric shim if needed)
from xreentrancy_graph import CrossContractReentrancyGraphBuilder

REENTRANCY_DETECTOR_PREFIX = "reentrancy-"


def victims_from_graph(data, meta) -> set:
    """Functions with >=1 outgoing derived CAN_REENTER edge.

    Covers both CAN_REENTER types: Function->Function (known re-entry
    candidate with state overlap) and Function->ExternalTarget (unknown
    target: the external party itself is the candidate).
    """
    fn_names = meta["node_names"]["Function"]
    out = set()
    for edge_type in (
        ("Function", "CAN_REENTER", "Function"),
        ("Function", "CAN_REENTER", "ExternalTarget"),
    ):
        for src, _ in data[edge_type].edge_index.t().tolist():
            out.add(fn_names[src])
    return out


def evaluate(target: str) -> dict:
    builder = CrossContractReentrancyGraphBuilder(target)
    data, meta = builder.build(graph_label=None, weak_labels=True)
    weak = meta["weak"]

    ours = victims_from_graph(data, meta)
    slither = set(weak["victims"])
    tp, fp, fn = ours & slither, ours - slither, slither - ours

    return {
        "target": target,
        "nodes": {nt: data[nt].x.shape[0] for nt in data.node_types},
        "edges": {
            ",".join(et): data[et].edge_index.shape[1] for et in data.edge_types
        },
        "weak": weak,
        "victims_ours": sorted(ours),
        "victims_slither": sorted(slither),
        "tp": len(tp),
        "fp": len(fp),
        "fn": len(fn),
        "tp_set": sorted(tp),
        "fp_set": sorted(fp),
        "fn_set": sorted(fn),
        "errors": list(weak.get("errors", [])),
    }


def main() -> None:
    targets = sys.argv[1:]
    if not targets:
        print("usage: python evaluate_derivation.py <target.sol> [<target.sol> ...]")
        sys.exit(1)

    rows = []
    failed = []
    for target in targets:
        name = os.path.basename(target)
        try:
            res = evaluate(target)
        except Exception as exc:  # noqa: BLE001 - one bad contract must not abort a corpus run
            msg = f"{type(exc).__name__}: {exc}"
            print(f"\n=== {name}: TARGET FAILED: {msg[:400]}")
            failed.append({"target": target, "error": msg})
            continue
        rows.append(res)
        if res["errors"]:
            print(f"    detector errors: {res['errors']}")
        n = res["nodes"]
        print(
            f"\n=== {name} ({n['Contract']}c/{n['Function']}fn/"
            f"{n['StateVariable']}sv/{n['ExternalCallSite']}cs/{n['ExternalTarget']}et) "
            f"CRE={res['edges'].get('Function,CAN_REENTER,Function', 0)}"
            f"+{res['edges'].get('Function,CAN_REENTER,ExternalTarget', 0)} "
            f"weak_label={res['weak']['graph_label']}"
        )
        print(f"    ours:    {res['victims_ours']}")
        print(f"    slither: {res['victims_slither']}")
        for v in res["fp_set"]:
            print(f"    FP (ours-only): {v}")
        for v in res["fn_set"]:
            print(f"    FN (slither-only): {v}")

    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    n = len(rows)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    print(
        f"\n----- agreement over {n} targets ({len(failed)} failed) -----"
        f"\nTP={tp} FP={fp} FN={fn} "
        f"precision={prec if prec is not None else float('nan'):.3f} "
        f"recall={rec if rec is not None else float('nan'):.3f} "
        f"f1={f1 if f1 is not None else float('nan'):.3f}"
    )

    out_dir = os.path.dirname(os.path.abspath(targets[0]))
    out_path = os.path.join(out_dir, "evaluate_derivation.json")
    with open(out_path, "w") as f:
        json.dump({"rows": rows, "failed": failed}, f, indent=2)
    print(f"report written to {out_path}")


if __name__ == "__main__":
    main()
