"""evaluate_derivation.py — compare our CAN_REENTER derivation with Slither.

For each target contract this script:
  * builds the graph with weak labels (Slither's reentrancy-eth/no-eth),
  * defines OUR victims as functions with >=1 outgoing CAN_REENTER edge,
  * defines SLITHER's victims as functions flagged by the strict detectors,
  * reports per-contract TP/FP/FN plus micro precision/recall/F1, and
  * shows agreement between the weak graph label and our graph label.

Example:
    python evaluate_derivation.py contracts/*.sol
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import compat  # noqa: F401  # must precede torch_geometric imports
from xreentrancy_graph import CrossContractReentrancyGraphBuilder


def evaluate(target: str) -> Dict[str, Any]:
    builder = CrossContractReentrancyGraphBuilder(target)
    data, meta = builder.build(graph_label=None, weak_labels=True)
    weak = meta.get("weak") or {}

    fn_names = meta["node_names"]["Function"]
    cre = data["Function", "CAN_REENTER", "Function"].edge_index
    pairs = cre.t().tolist()

    our_victims = {fn_names[src] for src, _ in pairs}
    slither_victims = set(weak.get("victims") or [])
    edge_labels: List[int] = weak.get("can_reenter_edge_labels") or []

    return {
        "target": target,
        "nodes": sum(data[nt].x.shape[0] for nt in data.node_types),
        "edges": sum(data[et].edge_index.shape[1] for et in data.edge_types),
        "cre_edges": len(pairs),
        "our_victims": our_victims,
        "slither_victims": slither_victims,
        "weak_graph_label": weak.get("graph_label"),
        "our_graph_label": int(len(pairs) > 0),
        "detectors": weak.get("detectors", {}),
        "edge_labels_pos": sum(edge_labels),
        "tp": len(our_victims & slither_victims),
        "fp": len(our_victims - slither_victims),
        "fn": len(slither_victims - our_victims),
        "errors": weak.get("errors", []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare CAN_REENTER derivation against Slither's "
        "reentrancy detectors (distant-supervision baseline)."
    )
    parser.add_argument("targets", nargs="+", help=".sol files or project dirs")
    args = parser.parse_args()

    header = (
        f"{'target':42} {'nodes':>5} {'edges':>5} {'CRE':>3} "
        f"{'weak':>4} {'ours':>4} {'TP':>2} {'FP':>2} {'FN':>2} {'edge+':>6}"
    )
    print(header)
    print("-" * len(header))

    totals = {"tp": 0, "fp": 0, "fn": 0}
    for target in args.targets:
        r = evaluate(target)
        weak_lbl = r["weak_graph_label"]
        print(
            f"{r['target'][:42]:42} {r['nodes']:5d} {r['edges']:5d} "
            f"{r['cre_edges']:3d} "
            f"{str(weak_lbl):>4} {r['our_graph_label']:4d} "
            f"{r['tp']:2d} {r['fp']:2d} {r['fn']:2d} "
            f"{r['edge_labels_pos']:3d}/{r['cre_edges']:<2d}"
        )
        for v in r["slither_victims"] - r["our_victims"]:
            print(f"    FN  slither-only victim: {v}")
        for v in r["our_victims"] - r["slither_victims"]:
            print(f"    FP  ours-only victim:    {v}")
        for err in r["errors"]:
            print(f"    !   detector error: {err}")
        totals["tp"] += r["tp"]
        totals["fp"] += r["fp"]
        totals["fn"] += r["fn"]

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print("-" * len(header))
    print(
        f"MICRO (victim sets): TP={tp} FP={fp} FN={fn}  "
        f"precision={precision:.3f} recall={recall:.3f} f1={f1:.3f}"
    )


if __name__ == "__main__":
    main()
