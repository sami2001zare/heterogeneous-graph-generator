# heterogeneous-graph-generator

Builds a structural **heterogeneous graph** from Solidity contracts (via
[Slither](https://github.com/crytic/slither)) and runs an **HGT**
(Heterogeneous Graph Transformer) model over it to classify graphs
(vulnerable vs. safe) and candidate `CAN_REENTER` edges.

## Schema

Nodes: `Contract`, `Function`, `StateVariable`, `ExternalCallSite`.

Edges (all always present in every graph, possibly empty — see
`NODE_TYPES` / `EDGE_TYPES` in `xreentrancy_graph.py`):

| Relation | Meaning |
|---|---|
| `HAS_FUNCTION`, `HAS_STATE` | contract → members |
| `INHERITS` | contract → base contract |
| `CALLS_INTERNAL` | function → function |
| `HAS_EXTERNAL_CALL`, `CALLS` | function → call site → target function |
| `READS`, `WRITES` | function → state variable |
| `INTERFERES` | writer → reader/writer of same state |
| `CAN_REENTER` | victim → re-entry candidate (derived) |
| `DEFERRED_UPDATE` | call site → state written after the call (derived) |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Slither needs a native solc on PATH, e.g.:
solc-select install 0.8.26 && solc-select use 0.8.26
```

> **Note:** `compat.py` must be imported before any `torch_geometric`
> import — torch >= 2.16 removed `torch.jit.script`, which torch-geometric
> 2.8.x still calls while importing `torch_geometric.nn`. All entry points
> (`run.py`, `train.py`, `xreentrancy_graph.py`) already import it first.

## Usage

```bash
# Build a graph for one contract, print its schema + run a forward pass:
python run.py

# Train the graph-level classifier on the example contracts:
python train.py

# Or build and save a graph for any target (file / project / address):
python xreentrancy_graph.py contracts/Vault.sol --out graph.pt

# Visualize a graph (accepts .sol or .pt) as a standalone HTML page:
python visualize.py contracts/Vault.sol            # writes Vault.html
python visualize.py graph.pt --out graph.html      # load a saved graph
python visualize.py contracts/Vault.sol --label 1  # add a graph-level label
python visualize.py contracts/Vault.sol --serve    # serve on http://0.0.0.0:8765
```

## Visualizer (`visualize.py`)

Renders any graph as a **single self-contained HTML file** (Cytoscape.js is
vendored in `vendor/` and embedded — no network needed to open it).

- **Highlighting:** `CAN_REENTER` edges are red/thick with a dashed animated
  glow; `DEFERRED_UPDATE` edges are amber/dashed — the two derived relations
  that matter for reentrancy stand out immediately.
- **Controls:** search box (dims non-matching nodes, Enter jumps to the
  first hit), per-relation checkboxes (dense relations like `INTERFERES` are
  off by default), layout switcher (`cose` / `breadthfirst` / `circle` /
  `concentric`), PNG export, hover-to-isolate-neighborhood.
- **Details panel:** click a node or edge to see decoded features —
  function names, state-variable names, call-site ids, and the boolean/count
  feature values spelled out (e.g. `can_reenter: yes`).
- Node labels come from `meta["node_names"]` when present (graphs saved by
  the current builder); legacy `.pt` files without meta still render with
  generic `Type #i` labels.


`contracts/` contains a vulnerable contract (`Vault.sol`, label 1) and a
safe counterpart (`SafeVault.sol`, label 0).

## Tests / known limitations

The builder does **not** yet model: deployed-instance/proxy storage
context, attacker-controlled callbacks, temporal feasibility, read-only
reentrancy, or whole-protocol transitive closure (see the module docstring
in `xreentrancy_graph.py`).
