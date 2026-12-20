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
```

`contracts/` contains a vulnerable contract (`Vault.sol`, label 1) and a
safe counterpart (`SafeVault.sol`, label 0).

## Tests / known limitations

The builder does **not** yet model: deployed-instance/proxy storage
context, attacker-controlled callbacks, temporal feasibility, read-only
reentrancy, or whole-protocol transitive closure (see the module docstring
in `xreentrancy_graph.py`).
