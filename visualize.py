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
}

for _nt, _spec in FEATURE_SPEC.items():
    assert len(_spec) == NODE_FEATURE_DIMS[_nt], (
        f"FEATURE_SPEC[{_nt!r}] has {len(_spec)} entries, "
        f"expected {NODE_FEATURE_DIMS[_nt]}"
    )

NODE_STYLE = {
    "Contract": {"color": "#4299e1", "shape": "round-rectangle", "size": 34},
    "Function": {"color": "#ed8936", "shape": "ellipse", "size": 26},
    "StateVariable": {"color": "#48bb78", "shape": "diamond", "size": 22},
    "ExternalCallSite": {"color": "#9f7aea", "shape": "triangle", "size": 24},
}

EDGE_STYLE: Dict[str, Dict[str, Any]] = {
    "HAS_FUNCTION": {"color": "#4a5568"},
    "HAS_STATE": {"color": "#4a5568"},
    "INHERITS": {"color": "#3182ce", "dash": True},
    "CALLS_INTERNAL": {"color": "#805ad5"},
    "HAS_EXTERNAL_CALL": {"color": "#319795"},
    "CALLS": {"color": "#319795"},
    "READS": {"color": "#38a169"},
    "WRITES": {"color": "#d69e2e"},
    "INTERFERES": {"color": "#b83280"},
    "CAN_REENTER": {"color": "#f56565", "width": 3.2, "label": "CAN_REENTER"},
    "DEFERRED_UPDATE": {
        "color": "#ed8936",
        "width": 2.4,
        "dash": True,
        "label": "DEFERRED_UPDATE",
    },
}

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

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f1218; --panel: #161b26; --border: #2a3242;
    --text: #e2e8f0; --muted: #8b97ab; --accent: #63b3ed;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    display: flex; flex-direction: column;
    background: var(--bg); color: var(--text);
    font: 13px/1.45 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  header {
    display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
    padding: 10px 16px; background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  header h1 { font-size: 14px; margin: 0; font-weight: 600; }
  .badge {
    padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
    border: 1px solid var(--border); color: var(--muted);
  }
  .badge.vulnerable { background: #3a1520; color: #fc8181; border-color: #742a2a; }
  .badge.safe { background: #12301f; color: #68d391; border-color: #276749; }
  .stats { color: var(--muted); font-size: 12px; }
  .spacer { flex: 1; }
  button {
    background: #222a3a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  #main { display: flex; flex: 1; min-height: 0; }
  #side {
    width: 310px; min-width: 310px; overflow-y: auto;
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 12px 14px;
  }
  #cy { flex: 1; min-width: 0; }
  h2 {
    font-size: 11px; text-transform: uppercase; letter-spacing: .07em;
    color: var(--muted); margin: 16px 0 8px;
  }
  h2:first-child { margin-top: 0; }
  #search {
    width: 100%; padding: 7px 9px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--bg);
    color: var(--text); font-size: 13px;
  }
  #search:focus { outline: none; border-color: var(--accent); }
  .legend-row, .toggle-row {
    display: flex; align-items: center; gap: 8px; padding: 3px 0; font-size: 12.5px;
  }
  .swatch {
    width: 12px; height: 12px; border-radius: 3px; flex: none;
    border: 1px solid rgba(255,255,255,.18);
  }
  .line-swatch {
    width: 16px; height: 0; border-top: 3px solid; flex: none; border-radius: 2px;
  }
  .count { margin-left: auto; color: var(--muted); font-size: 11px; }
  .toggle-row input { accent-color: var(--accent); cursor: pointer; }
  .toggle-row label { cursor: pointer; flex: 1; }
  #details {
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; min-height: 90px; font-size: 12.5px;
  }
  #details .kind {
    display: inline-block; padding: 1px 8px; border-radius: 999px;
    font-size: 10.5px; font-weight: 700; letter-spacing: .04em;
    color: #0f1218; margin-bottom: 6px;
  }
  #details .name { word-break: break-all; font-weight: 600; margin-bottom: 4px; }
  #details .desc { color: var(--muted); margin: 6px 0; }
  #details table { border-collapse: collapse; width: 100%; margin-top: 4px; }
  #details td { padding: 2px 0; vertical-align: top; }
  #details td:first-child { color: var(--muted); padding-right: 10px; }
  #details td:last-child { text-align: right; font-variant-numeric: tabular-nums; }
  #details .empty { color: var(--muted); font-style: italic; }
  .hint { color: var(--muted); font-size: 11.5px; margin-top: 6px; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <span id="label-badge" class="badge"></span>
  <span id="stats" class="stats"></span>
  <span class="spacer"></span>
  <button data-layout="cose">Force</button>
  <button data-layout="breadthfirst">Hierarchical</button>
  <button data-layout="circle">Circle</button>
  <button data-layout="concentric">Concentric</button>
  <button id="fit">Fit</button>
  <button id="png">Export PNG</button>
</header>
<div id="main">
  <aside id="side">
    <h2>Search</h2>
    <input id="search" type="search" placeholder="Filter nodes by name…" autocomplete="off">
    <div class="hint">Hover a node to spotlight its neighborhood; click for details.</div>

    <h2>Node types</h2>
    <div id="node-legend"></div>

    <h2>Edge relations</h2>
    <div id="edge-toggles"></div>

    <h2>Details</h2>
    <div id="details"><span class="empty">Select a node or an edge.</span></div>
  </aside>
  <div id="cy"></div>
</div>

<script>
/*__CYTOSCAPE__*/
</script>
<script>
// __APP_START__
const CFG = /*__CFG_JSON__*/;

const NODE_STYLE = CFG.nodeStyle;
const EDGE_STYLE = CFG.edgeStyle;
const REL_DESC = CFG.relDesc;

/* ---------- elements ---------- */
const elements = {
  nodes: CFG.graph.nodes.map(n => ({
    data: { id: n.id, label: n.label, name: n.name, ntype: n.type },
  })),
  edges: CFG.graph.edges.map((e, i) => ({
    data: { id: "e" + i, source: e.s, target: e.t, rel: e.rel },
  })),
};

/* ---------- style ---------- */
const style = [
  {
    selector: "node",
    style: {
      label: "data(label)",
      "text-valign": "bottom",
      "text-halign": "center",
      "text-margin-y": 6,
      "text-wrap": "wrap",
      "text-max-width": 130,
      "font-size": 9.5,
      color: "#e2e8f0",
      "text-outline-color": "#0f1218",
      "text-outline-width": 2.5,
      "background-color": "#718096",
      width: 24, height: 24,
      "border-width": 0,
    },
  },
  {
    selector: "edge",
    style: {
      width: 1.4,
      "line-color": "#4a5568",
      "target-arrow-color": "#4a5568",
      "target-arrow-shape": "triangle",
      "arrow-scale": 0.7,
      "curve-style": "bezier",
      opacity: 0.92,
      label: "",
      "font-size": 8,
      color: "#fc8181",
      "text-rotation": "autorotate",
      "text-margin-y": -9,
      "text-outline-color": "#0f1218",
      "text-outline-width": 2,
    },
  },
  { selector: ".dimmed", style: { opacity: 0.1 } },
  { selector: ".searchHide", style: { display: "none" } },
  { selector: ".relOff", style: { display: "none" } },
  {
    selector: "node.highlighted",
    style: { "border-width": 3, "border-color": "#ffffff" },
  },
];

for (const [nt, s] of Object.entries(NODE_STYLE)) {
  style.push({
    selector: `node[ntype = "${nt}"]`,
    style: {
      "background-color": s.color,
      shape: s.shape,
      width: s.size,
      height: s.size,
      "font-size": nt === "Contract" ? 11 : 9.5,
      "font-weight": nt === "Contract" ? 700 : 400,
    },
  });
}
for (const [rel, s] of Object.entries(EDGE_STYLE)) {
  const st = {
    "line-color": s.color,
    "target-arrow-color": s.color,
  };
  if (s.width) st.width = s.width;
  if (s.dash) st["line-style"] = "dashed";
  if (s.label) st.label = s.label;
  style.push({ selector: `edge[rel = "${rel}"]`, style: st });
}

/* ---------- cytoscape ---------- */
const cy = cytoscape({
  container: document.getElementById("cy"),
  elements,
  style,
  layout: { name: "cose", animate: false, fit: true },
  wheelSensitivity: 0.25,
});

/* ---------- header / legend / toggles ---------- */
const labelEl = document.getElementById("label-badge");
if (CFG.graph.label === null || CFG.graph.label === undefined) {
  labelEl.textContent = "unlabeled";
} else {
  labelEl.textContent = "label: " + (LABEL_TEXT(CFG.graph.label));
  labelEl.classList.add(CFG.graph.label === 1 ? "vulnerable" : "safe");
}
function LABEL_TEXT(v) {
  return v === 1 ? "vulnerable (1)" : v === 0 ? "safe (0)" : String(v);
}
document.getElementById("stats").textContent =
  `${CFG.graph.nodes.length} nodes · ${CFG.graph.edges.length} edges`;

const nodeLegend = document.getElementById("node-legend");
for (const [nt, s] of Object.entries(NODE_STYLE)) {
  const n = CFG.graph.node_stats[nt] || 0;
  const row = document.createElement("div");
  row.className = "legend-row";
  row.innerHTML =
    `<span class="swatch" style="background:${s.color}"></span>` +
    `<span>${nt}</span><span class="count">${n}</span>`;
  nodeLegend.appendChild(row);
}

const relOn = {};
const edgeToggles = document.getElementById("edge-toggles");
const orderedRels = Object.keys(EDGE_STYLE).filter(
  r => (CFG.graph.edge_stats[r] || 0) > 0
);
for (const rel of orderedRels) {
  relOn[rel] = !CFG.defaultOff.includes(rel);
  const s = EDGE_STYLE[rel];
  const row = document.createElement("div");
  row.className = "toggle-row";
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.checked = relOn[rel];
  cb.id = "rel-" + rel;
  const lb = document.createElement("label");
  lb.htmlFor = cb.id;
  lb.innerHTML =
    `<span class="line-swatch" style="border-top-color:${s.color}` +
    `${s.dash ? "; border-top-style:dashed" : ""}"></span> ${rel}`;
  const cnt = document.createElement("span");
  cnt.className = "count";
  cnt.textContent = CFG.graph.edge_stats[rel];
  cb.addEventListener("change", () => {
    relOn[rel] = cb.checked;
    applyRelVisibility();
  });
  row.append(cb, lb, cnt);
  edgeToggles.appendChild(row);
}
function applyRelVisibility() {
  for (const [rel, on] of Object.entries(relOn)) {
    cy.edges(`[rel = "${rel}"]`).forEach(e => e.toggleClass("relOff", !on));
  }
}
applyRelVisibility();

/* ---------- details panel ---------- */
const details = document.getElementById("details");
function esc(s) {
  return String(s).replace(/[&<>"']/g, c =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function showNode(node) {
  const d = node.data();
  const s = NODE_STYLE[d.ntype] || { color: "#718096" };
  const rows = (d.features || [])
    .map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`)
    .join("");
  details.innerHTML =
    `<span class="kind" style="background:${s.color}">${esc(d.ntype)}</span>` +
    `<div class="name">${esc(d.name)}</div>` +
    (rows ? `<table>${rows}</table>`
          : `<div class="desc">All model features at default values.</div>`);
}
function showEdge(edge) {
  const rel = edge.data("rel");
  const s = EDGE_STYLE[rel] || { color: "#718096" };
  const src = edge.source().data("name");
  const dst = edge.target().data("name");
  details.innerHTML =
    `<span class="kind" style="background:${s.color}; color:#0f1218">${esc(rel)}</span>` +
    `<div class="name">${esc(src)}<br>→ ${esc(dst)}</div>` +
    (REL_DESC[rel] ? `<div class="desc">${esc(REL_DESC[rel])}</div>` : "");
}
function clearDetails() {
  details.innerHTML = `<span class="empty">Select a node or an edge.</span>`;
}
cy.on("mouseover", "node", e => {
  cy.elements().addClass("dimmed");
  e.target.closedNeighborhood().removeClass("dimmed");
  e.target.addClass("highlighted");
});
cy.on("mouseout", "node", e => {
  cy.elements().removeClass("dimmed");
  e.target.removeClass("highlighted");
});
cy.on("tap", "node", e => showNode(e.target));
cy.on("tap", "edge", e => showEdge(e.target));
cy.on("tap", evt => { if (evt.target === cy) clearDetails(); });

/* ---------- search ---------- */
const search = document.getElementById("search");
search.addEventListener("input", () => {
  const q = search.value.trim().toLowerCase();
  cy.nodes().forEach(n => {
    const hit = !q ||
      n.data("name").toLowerCase().includes(q) ||
      n.data("label").toLowerCase().includes(q);
    n.toggleClass("searchHide", !hit);
  });
  cy.edges().forEach(e => {
    e.toggleClass("searchHide",
      e.source().hasClass("searchHide") || e.target().hasClass("searchHide"));
  });
  if (q) cy.fit();
});

/* ---------- toolbar ---------- */
document.querySelectorAll("button[data-layout]").forEach(btn => {
  btn.addEventListener("click", () => {
    const name = btn.dataset.layout;
    const opts = { name, animate: false, fit: true };
    if (name === "breadthfirst") {
      Object.assign(opts, { directed: true, spacingFactor: 1.25 });
    } else if (name === "cose") {
      Object.assign(opts, {
        idealEdgeLength: 95, nodeRepulsion: 6000, gravity: 0.25, numIter: 400,
      });
    } else if (name === "concentric") {
      Object.assign(opts, {
        minNodeSpacing: 26, levelWidth: () => 2,
        concentric: n => n.degree(),
      });
    }
    cy.layout(opts).run();
  });
});
document.getElementById("fit").addEventListener("click", () => cy.fit());
document.getElementById("png").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = cy.png({ full: true, bg: "#0f1218", scale: 2 });
  a.download = (CFG.title || "graph").replace(/[^\w.-]+/g, "_") + ".png";
  a.click();
});
new ResizeObserver(() => cy.resize()).observe(document.getElementById("cy"));
// __APP_END__
</script>
</body>
</html>
"""


def render_html(title: str, cfg: Dict[str, Any]) -> str:
    if not VENDOR_JS.is_file():
        sys.exit(
            f"error: missing {VENDOR_JS} (vendored Cytoscape.js). "
            "Restore vendor/cytoscape.min.js to generate visualizations."
        )
    lib = VENDOR_JS.read_text(encoding="utf-8")
    cfg_json = (
        json.dumps(cfg, separators=(",", ":"))
        .replace("</", "<\\/")          # keep JSON inside <script> safe
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    html = TEMPLATE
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
