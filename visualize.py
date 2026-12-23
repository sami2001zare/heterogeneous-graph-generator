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
from collections import Counter, defaultdict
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
        "color": "#3182ce", "dash": True, "group": "calls", "bow": True,
        "short": "inherits", "all": "inherits",
    },
    "CALLS_INTERNAL": {
        "color": "#805ad5", "group": "calls", "bow": True,
        "short": "internal call", "all": "internal call",
    },
    "HAS_MODIFIER": {
        "color": "#667eea", "group": "calls", "bow": True,
        "short": "modifier", "all": "modifier",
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
    "INTERFERES": {"color": "#b83280", "group": "data", "bow": True,
                   "short": "", "all": "interferes"},
    "CAN_REENTER": {
        "color": "#f56565", "width": 3.4, "group": "derived", "bow": True,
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
    "HAS_MODIFIER": (
        "Function executes with this modifier — the modifier body wraps "
        "the function body, so its call sites run in this function's "
        "context."
    ),
    "HAS_EXTERNAL_CALL": "Function contains this external call site.",
    "CALLS": "External call site targets this function.",
    "CALLS_UNKNOWN": (
        "Call site targets code outside the analysis scope "
        "(unresolved recipient or contract)."
    ),
}

LABEL_TEXT = {0: "safe", 1: "vulnerable"}


# ---------------------------------------------------------------------------
# Structured (banded) layout
# ---------------------------------------------------------------------------

# Column x-positions inside a contract band, and the shared column for
# external targets. The pad offsets below mirror the pad math in
# visualize_template.html (PAD_X_L / PAD_X_R / PAD_X_C / PAD_BOTTOM) —
# keep the two in sync.
COL_X: Dict[str, float] = {
    "StateVariable": 140.0,
    "Contract": 420.0,
    "Function": 780.0,
    "ExternalCallSite": 1120.0,
}
TARGET_X = 1460.0
PITCH = 56.0       # vertical spacing between stacked members
BAND_PAD = 80.0    # clear space above/below a band's member stack


def _node_index(node_id: str) -> int:
    """Numeric suffix of an id like 'Function:12' (builder order)."""
    try:
        return int(node_id.rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return 0


def compute_structured_layout(
    graph: Dict[str, Any]
) -> Tuple[Dict[str, List[float]], Dict[str, str]]:
    """Deterministic banded layout: returns (positions, parents).

    One horizontal band per contract, base contracts stacked above the
    contracts that inherit from them. Inside a band, members sit in fixed
    columns (state variables | contract | functions | call sites) so the
    dense relations (HAS_FUNCTION, READS/WRITES, HAS_EXTERNAL_CALL, CALLS)
    only ever span adjacent columns. External targets share a single
    right-hand column.

    Parents (child -> contract) drive the boxed containers that the
    template draws via Cytoscape compound nodes.
    """
    nodes = graph["nodes"]
    edges = graph["edges"]
    ntype = {n["id"]: n["type"] for n in nodes}

    # Parenting from the containment edges.
    parent: Dict[str, str] = {}
    fn_owner: Dict[str, str] = {}
    cs_owner: Dict[str, str] = {}
    for e in edges:
        if e["rel"] == "HAS_FUNCTION":
            parent[e["t"]] = e["s"]
            fn_owner[e["t"]] = e["s"]
        elif e["rel"] == "HAS_STATE":
            parent[e["t"]] = e["s"]
    for e in edges:
        if e["rel"] == "HAS_EXTERNAL_CALL":
            cs_owner[e["t"]] = e["s"]
            if e["s"] in fn_owner:
                parent.setdefault(e["t"], fn_owner[e["s"]])
    parent = {c: p for c, p in parent.items() if c in ntype and p in ntype}

    # Contract order: bases before derived (DFS post-order over INHERITS).
    bases: Dict[str, List[str]] = defaultdict(list)
    for e in edges:
        if e["rel"] == "INHERITS" and e["s"] in ntype and e["t"] in ntype:
            bases[e["s"]].append(e["t"])
    order: List[str] = []
    seen: set = set()
    visiting: set = set()

    def _visit(cid: str) -> None:
        if cid in seen or cid in visiting:
            return
        visiting.add(cid)
        for base in bases.get(cid, []):
            _visit(base)
        visiting.discard(cid)
        seen.add(cid)
        order.append(cid)

    for n in nodes:
        if n["type"] == "Contract":
            _visit(n["id"])

    # Members per contract, ordered for readable edge parallelism:
    # functions in declaration order, call sites under their owner.
    members: Dict[str, List[str]] = defaultdict(list)
    for cid, pid in parent.items():
        if ntype[cid] != "Contract":
            members[pid].append(cid)

    positions: Dict[str, List[float]] = {}
    y_cursor = 0.0

    for cid in order:
        mem = members.get(cid, [])
        svs = sorted((m for m in mem if ntype[m] == "StateVariable"), key=_node_index)
        fns = sorted((m for m in mem if ntype[m] == "Function"), key=_node_index)
        css = sorted(
            (m for m in mem if ntype[m] == "ExternalCallSite"),
            key=lambda m: (_node_index(cs_owner.get(m, m)), _node_index(m)),
        )
        known = set(svs) | set(fns) | set(css)
        fns = fns + sorted((m for m in mem if m not in known), key=_node_index)

        n = max(len(fns), len(svs), len(css), 1)
        stack = (n - 1) * PITCH
        center = y_cursor + (stack + 2 * BAND_PAD) / 2
        positions[cid] = [COL_X["Contract"], center]

        def _place(ids: List[str], col: str) -> None:
            k = len(ids)
            for i, nid in enumerate(ids):
                positions[nid] = [
                    COL_X[col],
                    center - (k - 1) * PITCH / 2 + i * PITCH,
                ]

        _place(svs, "StateVariable")
        _place(fns, "Function")
        _place(css, "ExternalCallSite")
        y_cursor += stack + 2 * BAND_PAD

    # External targets: one shared column, vertically centred overall.
    targets = sorted(
        (n["id"] for n in nodes if n["type"] == "ExternalTarget"), key=_node_index
    )
    for i, tid in enumerate(targets):
        positions[tid] = [
            TARGET_X,
            y_cursor / 2 - (len(targets) - 1) * PITCH / 2 + i * PITCH,
        ]

    # Defensive: anything unplaced (orphan members) goes below the bands.
    stray_y = y_cursor + BAND_PAD
    stray_count: Dict[str, int] = defaultdict(int)
    for n in nodes:
        if n["id"] in positions:
            continue
        col = n["type"] if n["type"] in COL_X else "Function"
        positions[n["id"]] = [COL_X[col], stray_y + stray_count[n["type"]] * PITCH]
        stray_count[n["type"]] += 1

    return positions, parent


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
    """Canvas label, kept short so the structured layout stays readable.

    The full name (contract prefix, parameter types) remains in the node's
    `name` and is shown in the tooltip and the details panel.
    """
    if node_type == "Function" and "(" in name:
        # "Vault.withdraw(uint256)" -> "withdraw()"
        return name.split("(")[0].split(".")[-1] + "()"
    if node_type == "StateVariable" and "." in name:
        # "Vault.balances" -> "balances"
        return name.split(".")[-1]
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
    positions, parents = compute_structured_layout(graph)

    cfg = {
        "title": Path(target).name,
        "graph": graph,
        "positions": positions,
        "parents": parents,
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
