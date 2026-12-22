"""visualize.py — render a heterogeneous reentrancy graph as standalone HTML.

Examples:
    python visualize.py contracts/Vault.sol              # -> Vault.html
    python visualize.py graph.pt --out mygraph.html
    python visualize.py contracts/Vault.sol --serve --port 8765

The output is a single self-contained HTML file (Cytoscape.js is embedded
from vendor/cytoscape.min.js), so it can be opened offline or shared.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import compat  # noqa: F401  # must precede torch_geometric imports
import torch

from xreentrancy_graph import (
    NODE_FEATURE_DIMS,
    CrossContractReentrancyGraphBuilder,
)

VENDOR_JS = Path(__file__).parent / "vendor" / "cytoscape.min.js"
TEMPLATE_PATH = Path(__file__).parent / "visualize_template.html"

# Human-readable feature specs, must mirror the feature functions in
# xreentrancy_graph.py (value kind is either "bool" or the clip cap used
# by _clip(value, cap), from which the raw count is recovered as v * cap).
FEATURE_SPEC: Dict[str, List[Tuple[str, Any]]] = {
    "Contract": [
        ("is_interface", "bool"),
        ("num_functions", 32),
        ("num_state_variables", 32),
        ("num_external_calls", 32),
        ("has_reentrancy_guard", "bool"),
        ("num_inherited_contracts", 8),
    ],
    "Function": [
        ("visibility: external", "bool"),
        ("visibility: public", "bool"),
        ("visibility: internal", "bool"),
        ("visibility: private", "bool"),
        ("payable", "bool"),
        ("view", "bool"),
        ("pure", "bool"),
        ("has nonreentrant modifier", "bool"),
        ("num_parameters", 8),
        ("num_return_values", 4),
        ("num_state_reads", 16),
        ("num_state_writes", 16),
        ("num_external_calls", 8),
        ("num_internal_calls", 16),
        ("is_constructor", "bool"),
        ("is_fallback_or_receive", "bool"),
    ],
    "StateVariable": [
        ("is_mapping", "bool"),
        ("is_address", "bool"),
        ("is_integer", "bool"),
        ("is_boolean", "bool"),
        ("num_reads", 16),
        ("num_writes", 16),
        ("name suggests balance", "bool"),
        ("is_constant", "bool"),
    ],
    "ExternalCallSite": [
        ("high-level call", "bool"),
        ("low-level call", "bool"),
        ("send", "bool"),
        ("transfer", "bool"),
        ("sends value", "bool"),
        ("captures return value", "bool"),
        ("target function resolved", "bool"),
        ("destination contract resolved", "bool"),
    ],
    "ExternalTarget": [
        ("call sites targeting it", 16),
        ("target is msg.sender/tx.origin", "bool"),
    ],
}

for _nt, _spec in FEATURE_SPEC.items():
    assert len(_spec) == NODE_FEATURE_DIMS[_nt], (
        f"FEATURE_SPEC[{_nt!r}] has {len(_spec)} entries, "
        f"expected {NODE_FEATURE_DIMS[_nt]}"
    )

NODE_STYLE = {
    "Contract": {
        "color": "#4299e1", "shape": "round-rectangle", "size": 42,
        "desc": "Top-level contract, interface or library",
    },
    "Function": {
        "color": "#ed8936", "shape": "ellipse", "size": 30,
        "desc": "Function, constructor, modifier, receive or fallback",
    },
    "StateVariable": {
        "color": "#48bb78", "shape": "diamond", "size": 26,
        "desc": "State variable declared by a contract",
    },
    "ExternalCallSite": {
        "color": "#9f7aea", "shape": "triangle", "size": 28,
        "desc": "One external call inside a function body",
    },
    "ExternalTarget": {
        "color": "#22d3ee", "shape": "hexagon", "size": 26,
        "desc": "Unresolved / out-of-scope call destination (outside the analyzed code)",
    },
}

# short: label drawn on the canvas by default ("" = unlabeled).
# all:   label used when "Show all edge labels" is ticked.
EDGE_STYLE: Dict[str, Dict[str, Any]] = {
    "HAS_FUNCTION": {
        "color": "#4a5568", "group": "containment", "short": "", "all": "declares fn",
    },
    "HAS_STATE": {
        "color": "#4a5568", "group": "containment", "short": "", "all": "declares var",
    },
    "HAS_EXTERNAL_CALL": {
        "color": "#4a5568", "group": "containment", "short": "", "all": "declares call",
    },
    "INHERITS": {
        "color": "#3182ce", "dash": True, "group": "calls",
        "short": "inherits", "all": "inherits",
    },
    "CALLS_INTERNAL": {
        "color": "#805ad5", "group": "calls",
        "short": "internal call", "all": "internal call",
    },
    "CALLS": {
        "color": "#319795", "group": "calls", "short": "calls", "all": "calls",
    },
    "CALLS_UNKNOWN": {
        "color": "#8b949e", "dash": True, "group": "calls",
        "short": "external", "all": "external",
    },
    "READS": {"color": "#38a169", "group": "data", "short": "", "all": "reads"},
    "WRITES": {"color": "#d69e2e", "group": "data", "short": "", "all": "writes"},
    "INTERFERES": {"color": "#b83280", "group": "data", "short": "", "all": "interferes"},
    "CAN_REENTER": {
        "color": "#f56565", "width": 3.4, "group": "derived",
        "short": "can re-enter", "all": "can re-enter",
    },
    "DEFERRED_UPDATE": {
        "color": "#ed8936", "width": 2.6, "dash": True, "group": "derived",
        "short": "deferred write", "all": "deferred write",
    },
}

# Legend grouping for the relation toggles (order matters: GROUP_ORDER below).
REL_GROUPS = {
    "derived": "Derived — reentrancy signals",
    "calls": "Call structure",
    "containment": "Containment",
    "data": "Data flow (dense)",
}
GROUP_ORDER = ["derived", "calls", "containment", "data"]

# Relations hidden until the user ticks them (keeps the first view readable).
DEFAULT_OFF = {"READS", "WRITES", "INTERFERES"}

REL_DESC = {
    "CAN_REENTER": (
        "Victim → re-entry candidate. The victim performs an external call "
        "and writes state afterwards; the candidate touches the same state, "
        "so a malicious callback can re-enter."
    ),
    "DEFERRED_UPDATE": (
        "State variable written after this external call site "
        "(effects-after-interaction)."
    ),
    "INTERFERES": "Shares state with another function (reader/writer conflict).",
    "READS": "Function reads this state variable.",
    "WRITES": "Function writes this state variable.",
    "HAS_FUNCTION": "Contract declares this function.",
    "HAS_STATE": "Contract declares this state variable.",
    "INHERITS": "Contract inherits from this base contract.",
    "CALLS_INTERNAL": "Internal (intra-contract) call.",
    "HAS_EXTERNAL_CALL": "Function contains this external call site.",
    "CALLS": "External call site targets this function.",
    "CALLS_UNKNOWN": (
        "Call site targets code outside the analysis scope "
        "(unresolved recipient or contract)."
    ),
}

LABEL_TEXT = {0: "safe", 1: "vulnerable"}


# ---------------------------------------------------------------------------
# Graph loading / extraction
# ---------------------------------------------------------------------------

def load_graph(target: str, label: Optional[int]) -> Tuple[Any, Optional[Dict]]:
    """Return (HeteroData, meta-or-None) for a .sol/.pt target."""
    if target.endswith(".pt"):
        # Our own artifact; HeteroData is a custom class, so the restricted
        # unpickler (weights_only=True) cannot load it.
        obj = torch.load(target, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "data" in obj:
            return obj["data"], obj.get("meta")
        return obj, None  # legacy format: bare HeteroData without meta
    builder = CrossContractReentrancyGraphBuilder(target)
    return builder.build(graph_label=label)


def short_label(node_type: str, name: str) -> str:
    if node_type == "ExternalCallSite" and "::" in name:
        fn, _node, call = name.split("::", 2)
        fn_short = fn.split("(")[0].split(".")[-1] + "()"
        return f"{fn_short}: {call}"
    return name


def format_features(node_type: str, values: List[float]) -> List[List[str]]:
    """Return [label, display] pairs for non-default features only."""
    spec = FEATURE_SPEC.get(node_type, [])
    if len(values) != len(spec):
        # Feature set drifted from FEATURE_SPEC — show raw values instead.
        return [
            [f"feature[{i}]", f"{v:.3g}"]
            for i, v in enumerate(values)
            if abs(v) > 1e-9
        ]
    out: List[List[str]] = []
    for (name, kind), v in zip(spec, values):
        if kind == "bool":
            if v >= 0.5:
                out.append([name, "yes"])
        else:
            count = int(round(v * int(kind)))
            if count > 0:
                out.append([name, str(count)])
    return out


def extract(data: Any, meta: Optional[Dict]) -> Dict[str, Any]:
    names: Dict[str, List[str]] = (meta or {}).get("node_names", {})
    node_ids = set()
    nodes: List[Dict[str, Any]] = []

    for nt in data.node_types:
        store = data[nt]
        if "x" not in store:
            continue
        x = store.x
        nt_names = names.get(nt) or []
        for i in range(x.shape[0]):
            full = nt_names[i] if i < len(nt_names) else f"{nt} #{i}"
            nid = f"{nt}:{i}"
            node_ids.add(nid)
            nodes.append(
                {
                    "id": nid,
                    "type": nt,
                    "label": short_label(nt, full),
                    "name": full,
                    "features": format_features(nt, x[i].tolist()),
                }
            )

    edges: List[Dict[str, str]] = []
    seen = set()
    edge_stats: Counter = Counter()
    for st, rel, dt in data.edge_types:
        ei = data[st, rel, dt].edge_index
        for s, t in ei.t().tolist():
            sid, tid = f"{st}:{s}", f"{dt}:{t}"
            if sid not in node_ids or tid not in node_ids:
                continue  # defensive: skip dangling endpoints
            key = (sid, rel, tid)
            if key in seen:
                continue  # builder can emit duplicate pairs via multi call-sites
            seen.add(key)
            edges.append({"s": sid, "t": tid, "rel": rel})
            edge_stats[rel] += 1

    label: Optional[int] = None
    if hasattr(data, "y") and data.y is not None:
        label = int(data.y.reshape(-1)[0])

    return {
        "nodes": nodes,
        "edges": edges,
        "node_stats": dict(Counter(n["type"] for n in nodes)),
        "edge_stats": dict(edge_stats),
        "label": label,
    }


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------


def render_html(title: str, cfg: Dict[str, Any]) -> str:
    for required in (VENDOR_JS, TEMPLATE_PATH):
        if not required.is_file():
            sys.exit(
                f"error: missing {required}. "
                "Restore vendor/cytoscape.min.js and visualize_template.html "
                "to generate visualizations."
            )
    lib = VENDOR_JS.read_text(encoding="utf-8")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    cfg_json = (
        json.dumps(cfg, separators=(",", ":"))
        .replace("</", "<\\/")          # keep JSON inside <script> safe
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    html = template
    html = html.replace("/*__CYTOSCAPE__*/", lib)
    html = html.replace("/*__CFG_JSON__*/", cfg_json)
    html = html.replace("__TITLE__", title.replace("&", "&amp;").replace("<", "&lt;"))
    return html


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a heterogeneous reentrancy graph as standalone HTML."
    )
    parser.add_argument("target", help="Solidity file (.sol) or saved graph (.pt)")
    parser.add_argument(
        "--out", default=None,
        help="output HTML path (default: <target stem>.html in the cwd)",
    )
    parser.add_argument(
        "--label", type=int, choices=(0, 1), default=None,
        help="graph label when building from .sol (0=safe, 1=vulnerable)",
    )
    parser.add_argument(
        "--serve", action="store_true",
        help="serve the generated page over HTTP instead of only writing it",
    )
    parser.add_argument("--port", type=int, default=8765, help="port for --serve")
    args = parser.parse_args()

    target = args.target
    if not Path(target).exists():
        sys.exit(f"error: {target} does not exist")

    print(f"Loading {target} …")
    data, meta = load_graph(target, args.label)
    graph = extract(data, meta)

    cfg = {
        "title": Path(target).name,
        "graph": graph,
        "meta": meta or {},
        "nodeStyle": NODE_STYLE,
        "edgeStyle": EDGE_STYLE,
        "relDesc": REL_DESC,
        "relGroups": REL_GROUPS,
        "groupOrder": GROUP_ORDER,
        "defaultOff": sorted(DEFAULT_OFF),
    }
    title = Path(target).name
    if graph["label"] is not None:
        title += f" — {LABEL_TEXT.get(graph['label'], graph['label'])}"
    html = render_html(title, cfg)

    out = Path(args.out) if args.out else Path(Path(target).stem + ".html")
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KiB)")
    print(
        f"  nodes: {graph['node_stats']}  edges: {graph['edge_stats']}"
    )

    if args.serve:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (http.server API)
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
        print(f"Serving {out} at http://0.0.0.0:{args.port}/  (Ctrl-C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
