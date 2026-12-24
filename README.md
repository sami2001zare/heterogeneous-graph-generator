# heterogeneous-graph-generator

Builds a structural **heterogeneous graph** from Solidity contracts (via
[Slither](https://github.com/crytic/slither)) and runs an **HGT**
(Heterogeneous Graph Transformer) model over it to classify graphs
(vulnerable vs. safe) and candidate `CAN_REENTER` edges.

## Schema

Nodes: `Contract`, `Function`, `StateVariable`, `ExternalCallSite`,
`ExternalTarget` (synthetic sink for call sites whose destination is
unresolved or outside the analyzed code — e.g. `msg.sender`, an address
parameter).

Edges (all always present in every graph, possibly empty — see
`NODE_TYPES` / `EDGE_TYPES` in `xreentrancy_graph.py`):

| Relation | Meaning |
|---|---|
| `HAS_FUNCTION`, `HAS_STATE` | contract → members |
| `INHERITS` | contract → base contract |
| `CALLS_INTERNAL` | function → function |
| `HAS_MODIFIER` | function → its modifier (execution context: a call inside a modifier runs for every function using it) |
| `HAS_EXTERNAL_CALL`, `CALLS` | function → call site → target function |
| `CALLS_UNKNOWN` | call site → `ExternalTarget` (unresolved destination) |
| `READS`, `WRITES` | function → state variable |
| `INTERFERES` | writer → reader/writer of same state |
| `CAN_REENTER` | victim → re-entry candidate (derived): a known function with overlapping state, or an `ExternalTarget` when the destination is unknown/attacker-controlled (`msg.sender`) or the known callee lacks overlapping state — the external form is gated on reading the deferred state before the call |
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

# Compare our CAN_REENTER derivation against Slither's detectors:
python evaluate_derivation.py contracts/*.sol
```

## Weak labels

`build(weak_labels=True)` (the default) runs Slither's reentrancy detectors
and stores distant supervision in `meta["weak"]`:

- `graph_label` — 1 if `reentrancy-eth`/`reentrancy-no-eth` flags any
  function, 0 if the strict detectors ran clean, `None` if they failed;
- `detectors` / `victims` / `findings` — per-detector unique-function
  counts, flagged victim functions, and per-finding state variables;
- `can_reenter_edge_labels` — one 0/1 label per derived
  `CAN_REENTER` Function→Function edge (1 = Slither also flags the victim),
  parallel to that edge_index's columns;
- `can_reenter_et_labels` — the same for `CAN_REENTER` Function→ExternalTarget
  edges (unknown re-entry target).

`evaluate_derivation.py` aggregates these into a precision/recall/F1
baseline of our structural derivation vs. Slither. It accepts any list of
targets (a corpus folder works), records per-target failures instead of
aborting, and writes a JSON report next to the first target.

## Visualizer (`visualize.py`)

Renders any graph as a **single self-contained HTML file** (Cytoscape.js is
vendored in `vendor/` and embedded — no network needed to open it). The page
is built from `visualize_template.html`.

The default **structured layout** keeps heterogeneous graphs legible instead
of a force-directed hairball: one horizontal *band* per contract (base
contracts stacked above the contracts that inherit from them), boxed into a
container so it is always clear which functions, state variables and call
sites belong to which contract. Inside a band the members sit in fixed
columns — state variables | contract | functions | call sites — with the
external targets in a shared right-hand column, so the dense relations only
span adjacent columns. Same-column relations (`CAN_REENTER`,
`INTERFERES`, …) bow sideways instead of cutting through a stack, and
canvas labels are shortened (`withdraw()`, full signatures in the tooltip
and details). Positions are computed in `visualize.py`
(`compute_structured_layout`) and applied as a Cytoscape compound-node
preset; the other layouts are still available from the toolbar (switching
away drops the boxes, switching back restores them).

Three-panel layout:

- **Left — search + legends:** find nodes by name; toggle node types and
  relations on/off with counts. Relations are grouped (*Derived — reentrancy
  signals*, *Call structure*, *Containment*, *Data flow (dense)*), and dense
  relations (`READS`/`WRITES`/`INTERFERES`) start unchecked so the first
  view stays readable. Hovering a legend row spotlights that group on the
  canvas.
- **Center — canvas:** shape **and** color encode node types; key relations
  are labeled on the edges (`can re-enter`, `deferred write`, `calls`, …)
  with a *Show all edge labels* option for the rest. `CAN_REENTER` is
  red/thick, `DEFERRED_UPDATE` amber/dashed. Hover previews a neighborhood
  with a tooltip, click pins the selection, double-click zooms to a node,
  `Esc` clears. Five layouts (structured (boxed) / force-directed /
  top-down / circle / concentric) plus PNG export.
- **Right — details:** click any node or edge. Nodes show their type, a
  clickable **Connections** list (grouped by relation, jumps the selection
  through the graph) and decoded model features; edges show their
  description plus any other relations between the same pair of nodes.

Node labels come from `meta["node_names"]` when present (graphs saved by
the current builder); legacy `.pt` files without meta still render with
generic `Type #i` labels.


## Example contracts (`contracts/`)

| File | Label | What it exercises |
|---|---|---|
| `Vault.sol` | 1 (vulnerable) | minimal reentrancy: `this.onWithdraw` before the balance write |
| `SafeVault.sol` | 0 (safe) | checks-effects-interactions, no deferred write |
| `MilestoneEscrow.sol` | 1 (vulnerable) | interface + abstract base (`INHERITS`), modifiers, enums, structs, mappings, events, loops, `receive`/`fallback`, internal calls, a resolved self-hook (`CAN_REENTER` → `beforeRelease`, 7× `DEFERRED_UPDATE`), a known-callee callback edge (`CAN_REENTER` → `IArbiter`, via `dispute()`), and an unresolved low-level payout call |

All three build through the same pipeline and are used by `train.py`.

## Tests / known limitations

The builder does **not** yet model: deployed-instance/proxy storage
context, attacker-controlled callbacks, temporal feasibility, read-only
reentrancy, or whole-protocol transitive closure (see the module docstring
in `xreentrancy_graph.py`).
