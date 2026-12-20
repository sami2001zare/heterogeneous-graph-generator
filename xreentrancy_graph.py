"""
xreentrancy_graph.py

Structural heterogeneous graph builder for cross-contract reentrancy.

This implements the base schema:
  Nodes: Contract, Function, StateVariable, ExternalCallSite
  Edges: HAS_FUNCTION, HAS_STATE, INHERITS, CALLS_INTERNAL,
         HAS_EXTERNAL_CALL, CALLS, READS, WRITES, INTERFERES,
         CAN_REENTER, DEFERRED_UPDATE

It does NOT yet model:
  - deployed contract instance / proxy storage context
  - attacker-controlled callback contracts
  - temporal feasibility / transaction trace constraints
  - read-only reentrancy without state writes
  - whole-protocol transitive closure
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

import compat  # noqa: F401  # must precede torch_geometric imports
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, global_mean_pool
from slither import Slither

_EXTERNAL_IR_NAMES = {"HighLevelCall", "LowLevelCall", "Send", "Transfer"}

# Canonical graph schema. Every graph produced by ``build()`` contains ALL of
# these node and edge types (empty tensors when the graph has none), so that
# graphs can be batched together and consumed by a model built from any
# graph's metadata:
#   * ``torch_geometric.data.Batch`` only preserves stores that exist in the
#     FIRST graph of a batch — a missing store would silently drop another
#     graph's edges (e.g. CAN_REENTER) or nodes.
#   * ``HGTConv`` fixes its edge-type parameterization from the metadata it
#     was constructed with — an unseen edge type raises KeyError.
NODE_TYPES = ("Contract", "Function", "StateVariable", "ExternalCallSite")

EDGE_TYPES = (
    ("Contract", "HAS_FUNCTION", "Function"),
    ("Contract", "HAS_STATE", "StateVariable"),
    ("Contract", "INHERITS", "Contract"),
    ("Function", "CALLS_INTERNAL", "Function"),
    ("Function", "HAS_EXTERNAL_CALL", "ExternalCallSite"),
    ("ExternalCallSite", "CALLS", "Function"),
    ("Function", "READS", "StateVariable"),
    ("Function", "WRITES", "StateVariable"),
    ("Function", "INTERFERES", "Function"),
    ("Function", "CAN_REENTER", "Function"),
    ("ExternalCallSite", "DEFERRED_UPDATE", "StateVariable"),
)

# Feature dimensions returned by the per-node feature functions in ``build``.
NODE_FEATURE_DIMS = {
    "Contract": 6,
    "Function": 16,
    "StateVariable": 8,
    "ExternalCallSite": 8,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _name(obj: Any, default: str = "?") -> str:
    return getattr(obj, "name", default) or default


def function_id(fn: Any) -> str:
    """Stable-ish id for a Slither Function object."""
    contract = getattr(fn, "contract", None)
    cname = _name(contract) if contract is not None else "?"
    params = ",".join(
        str(getattr(p, "type", "?")) for p in getattr(fn, "parameters", [])
    )
    return f"{cname}.{_name(fn)}({params})"


def state_variable_key(var: Any) -> str:
    contract = getattr(var, "contract", None)
    cname = _name(contract) if contract is not None else "?"
    return f"{cname}.{_name(var)}"


def is_external_ir(ir: Any) -> bool:
    return type(ir).__name__ in _EXTERNAL_IR_NAMES


def call_type_name(ir: Any) -> str:
    cls = type(ir).__name__
    if cls == "HighLevelCall":
        return "high_level"
    if cls == "LowLevelCall":
        return "low_level"
    if cls == "Send":
        return "send"
    if cls == "Transfer":
        return "transfer"
    return cls.lower()


def resolve_external_call(ir: Any) -> Tuple[Optional[str], Optional[str], Any]:
    """
    Return (destination_contract_name, target_function_name, target_function_obj).

    High-level calls may resolve to a Slither Function object. Low-level calls
    often do not resolve statically.
    """
    target_fn = getattr(ir, "function", None)
    if target_fn is not None and hasattr(target_fn, "name"):
        contract = getattr(target_fn, "contract", None)
        return (
            _name(contract) if contract is not None else None,
            getattr(target_fn, "name", None),
            target_fn,
        )

    destination = getattr(ir, "destination", None)
    contract = None
    if destination is not None and hasattr(destination, "functions"):
        contract = destination

    fname = getattr(ir, "function_name", None) or call_type_name(ir)
    return (
        _name(contract) if contract is not None else None,
        fname,
        None,
    )


def external_calls_in_node(node: Any) -> List[Any]:
    return [ir for ir in getattr(node, "irs", []) if is_external_ir(ir)]


def reachable_state_writes_after(start_node: Any) -> Dict[str, Any]:
    """
    Approximate 'effect after interaction': collect state-variable writes
    reachable from the call-site node in the intra-procedural CFG.

    Returns: {state_variable_key: write_node}
    """
    writes: Dict[str, Any] = {}
    visited = set()
    stack = list(getattr(start_node, "sons", []))

    # A node can contain both the call and a write after it; include its writes
    # as a conservative approximation.
    for var in getattr(start_node, "state_variables_written", []):
        writes[state_variable_key(var)] = start_node

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)

        for var in getattr(node, "state_variables_written", []):
            writes[state_variable_key(var)] = node

        stack.extend(getattr(node, "sons", []))

    return writes


def _clip(value: float, cap: float) -> float:
    return min(float(value), float(cap)) / float(cap)


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

class CrossContractReentrancyGraphBuilder:
    def __init__(
        self,
        target: str,
        etherscan_api_key: Optional[str] = None,
    ):
        kwargs: Dict[str, Any] = {}
        if etherscan_api_key:
            kwargs["etherscan_api_key"] = etherscan_api_key
        self.slither = Slither(target, **kwargs)
        self.contracts = [
            contract
            for compilation_unit in self.slither.compilation_units
            for contract in compilation_unit.contracts
        ]

    def build(
        self,
        function_labels: Optional[Dict[str, int]] = None,
        graph_label: Optional[int] = None,
        broaden_unresolved_calls_to_contract: bool = True,
    ) -> Tuple[HeteroData, Dict[str, Any]]:
        # ------------------------------------------------------------------
        # 1. Collect nodes
        # ------------------------------------------------------------------
        contracts: List[Any] = []
        seen_contracts = set()
        for contract in self.contracts:
            if id(contract) not in seen_contracts:
                seen_contracts.add(id(contract))
                contracts.append(contract)

        functions: List[Any] = []
        seen_functions = set()
        for contract in contracts:
            for fn in getattr(contract, "functions", []):
                if id(fn) not in seen_functions:
                    seen_functions.add(id(fn))
                    functions.append(fn)

        # Include modifier bodies as callable units? For now they are not
        # separate Function nodes. Their state effects are captured through
        # the function that uses them.

        state_vars: List[Any] = []
        state_vars_by_key: Dict[str, Any] = {}
        for contract in contracts:
            for var in getattr(contract, "state_variables", []):
                key = state_variable_key(var)
                if key not in state_vars_by_key:
                    state_vars_by_key[key] = var
                    state_vars.append(var)

        # Ensure every variable read/written by a function is represented.
        for fn in functions:
            for var in list(getattr(fn, "state_variables_read", [])) + list(
                getattr(fn, "state_variables_written", [])
            ):
                key = state_variable_key(var)
                if key not in state_vars_by_key:
                    state_vars_by_key[key] = var
                    state_vars.append(var)

        contract_idx = {id(c): i for i, c in enumerate(contracts)}
        function_idx = {id(f): i for i, f in enumerate(functions)}
        state_var_idx = {
            state_variable_key(v): i for i, v in enumerate(state_vars)
        }

        functions_by_contract: Dict[str, List[Any]] = defaultdict(list)
        functions_by_name: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
        for fn in functions:
            contract = getattr(fn, "contract", None)
            cname = _name(contract) if contract is not None else "?"
            functions_by_contract[cname].append(fn)
            functions_by_name[(cname, _name(fn))].append(fn)

        # ------------------------------------------------------------------
        # 2. Collect external call sites
        # ------------------------------------------------------------------
        call_sites: List[Dict[str, Any]] = []
        for owner_fn in functions:
            for node in getattr(owner_fn, "nodes", []):
                for ir in external_calls_in_node(node):
                    dest_contract, target_name, target_fn = resolve_external_call(ir)

                    # Resolve target function if Slither gave only a name.
                    if target_fn is None and dest_contract and target_name:
                        candidates = functions_by_name.get(
                            (dest_contract, target_name), []
                        )
                        if candidates:
                            target_fn = candidates[0]

                    call_sites.append(
                        {
                            "id": f"{function_id(owner_fn)}::node{getattr(node, 'node_id', '?')}::{call_type_name(ir)}",
                            "owner": owner_fn,
                            "node": node,
                            "ir": ir,
                            "call_type": call_type_name(ir),
                            "dest_contract": dest_contract,
                            "target_name": target_name,
                            "target_fn": target_fn,
                        }
                    )

        call_site_idx = {cs["id"]: i for i, cs in enumerate(call_sites)}

        # ------------------------------------------------------------------
        # 3. Build base edges
        # ------------------------------------------------------------------
        edge_pairs: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = defaultdict(list)

        def add_edge(
            src_type: str,
            rel: str,
            dst_type: str,
            src_idx: int,
            dst_idx: int,
        ) -> None:
            edge_pairs[(src_type, rel, dst_type)].append((src_idx, dst_idx))

        # Contract -> Function
        for fn in functions:
            contract = getattr(fn, "contract", None)
            if contract is not None and id(contract) in contract_idx:
                add_edge(
                    "Contract",
                    "HAS_FUNCTION",
                    "Function",
                    contract_idx[id(contract)],
                    function_idx[id(fn)],
                )

        # Contract -> StateVariable
        for contract in contracts:
            for var in getattr(contract, "state_variables", []):
                key = state_variable_key(var)
                if key in state_var_idx:
                    add_edge(
                        "Contract",
                        "HAS_STATE",
                        "StateVariable",
                        contract_idx[id(contract)],
                        state_var_idx[key],
                    )

        # Contract -> inherits Contract
        for contract in contracts:
            for parent in getattr(contract, "inheritance", []):
                if id(parent) in contract_idx:
                    add_edge(
                        "Contract",
                        "INHERITS",
                        "Contract",
                        contract_idx[id(contract)],
                        contract_idx[id(parent)],
                    )

        # Internal calls
        for fn in functions:
            for node in getattr(fn, "nodes", []):
                for ir in getattr(node, "irs", []):
                    if type(ir).__name__ == "InternalCall":
                        target = getattr(ir, "function", None)
                        if target is not None and id(target) in function_idx:
                            add_edge(
                                "Function",
                                "CALLS_INTERNAL",
                                "Function",
                                function_idx[id(fn)],
                                function_idx[id(target)],
                            )

        # Function -> external call site -> target function
        for cs in call_sites:
            owner_idx = function_idx[id(cs["owner"])]
            cs_idx = call_site_idx[cs["id"]]
            add_edge(
                "Function",
                "HAS_EXTERNAL_CALL",
                "ExternalCallSite",
                owner_idx,
                cs_idx,
            )

            target_fn = cs["target_fn"]
            if target_fn is not None and id(target_fn) in function_idx:
                add_edge(
                    "ExternalCallSite",
                    "CALLS",
                    "Function",
                    cs_idx,
                    function_idx[id(target_fn)],
                )
            elif (
                broaden_unresolved_calls_to_contract
                and cs["dest_contract"]
                and cs["dest_contract"] in functions_by_contract
            ):
                # Unresolved low-level call: conservatively connect to every
                # function in the destination contract.
                for candidate in functions_by_contract[cs["dest_contract"]]:
                    if id(candidate) in function_idx:
                        add_edge(
                            "ExternalCallSite",
                            "CALLS",
                            "Function",
                            cs_idx,
                            function_idx[id(candidate)],
                        )

        # State reads / writes
        read_count: Dict[str, int] = defaultdict(int)
        write_count: Dict[str, int] = defaultdict(int)

        for fn in functions:
            fn_idx = function_idx[id(fn)]

            for var in getattr(fn, "state_variables_read", []):
                key = state_variable_key(var)
                if key in state_var_idx:
                    read_count[key] += 1
                    add_edge(
                        "Function",
                        "READS",
                        "StateVariable",
                        fn_idx,
                        state_var_idx[key],
                    )

            for var in getattr(fn, "state_variables_written", []):
                key = state_variable_key(var)
                if key in state_var_idx:
                    write_count[key] += 1
                    add_edge(
                        "Function",
                        "WRITES",
                        "StateVariable",
                        fn_idx,
                        state_var_idx[key],
                    )

        # ------------------------------------------------------------------
        # 4. Function interference edges
        # ------------------------------------------------------------------
        readers: Dict[str, set] = defaultdict(set)
        writers: Dict[str, set] = defaultdict(set)

        for fn in functions:
            idx = function_idx[id(fn)]
            for var in getattr(fn, "state_variables_read", []):
                readers[state_variable_key(var)].add(idx)
            for var in getattr(fn, "state_variables_written", []):
                writers[state_variable_key(var)].add(idx)

        interference_seen = set()

        for key in set(readers) | set(writers):
            rs = readers.get(key, set())
            ws = writers.get(key, set())

            for writer in ws:
                for reader in rs:
                    if writer != reader and (writer, reader) not in interference_seen:
                        interference_seen.add((writer, reader))
                        add_edge(
                            "Function",
                            "INTERFERES",
                            "Function",
                            writer,
                            reader,
                        )

                for other_writer in ws:
                    if writer != other_writer and (writer, other_writer) not in interference_seen:
                        interference_seen.add((writer, other_writer))
                        add_edge(
                            "Function",
                            "INTERFERES",
                            "Function",
                            writer,
                            other_writer,
                        )

        # ------------------------------------------------------------------
        # 5. Derived reentrancy edges
        # ------------------------------------------------------------------
        # CAN_REENTER: victim function -> re-entry candidate function
        # DEFERRED_UPDATE: external call site -> state variable written after call
        for cs in call_sites:
            victim = cs["owner"]
            victim_idx = function_idx[id(victim)]

            deferred_writes = reachable_state_writes_after(cs["node"])
            if not deferred_writes:
                continue

            candidates: List[Any] = []
            if cs["target_fn"] is not None:
                candidates = [cs["target_fn"]]
            elif cs["dest_contract"] in functions_by_contract:
                candidates = functions_by_contract[cs["dest_contract"]]

            for target_fn in candidates:
                if id(target_fn) not in function_idx:
                    continue

                target_vars = set()
                for var in list(getattr(target_fn, "state_variables_read", [])) + list(
                    getattr(target_fn, "state_variables_written", [])
                ):
                    target_vars.add(state_variable_key(var))

                overlap = set(deferred_writes.keys()) & target_vars
                if not overlap:
                    continue

                target_idx = function_idx[id(target_fn)]
                add_edge(
                    "Function",
                    "CAN_REENTER",
                    "Function",
                    victim_idx,
                    target_idx,
                )

                cs_idx = call_site_idx[cs["id"]]
                for var_key in overlap:
                    if var_key in state_var_idx:
                        add_edge(
                            "ExternalCallSite",
                            "DEFERRED_UPDATE",
                            "StateVariable",
                            cs_idx,
                            state_var_idx[var_key],
                        )

        # ------------------------------------------------------------------
        # 6. Node features
        # ------------------------------------------------------------------
        contract_external_call_count: Dict[int, int] = defaultdict(int)
        for cs in call_sites:
            contract = getattr(cs["owner"], "contract", None)
            if contract is not None:
                contract_external_call_count[id(contract)] += 1

        def contract_feature(c: Any) -> List[float]:
            fns = list(getattr(c, "functions", []))
            has_guard = any(
                "nonreentrant" in _name(m).lower()
                for fn in fns
                for m in getattr(fn, "modifiers", [])
            )
            return [
                float(getattr(c, "is_interface", False)),
                _clip(len(fns), 32),
                _clip(len(getattr(c, "state_variables", [])), 32),
                _clip(contract_external_call_count[id(c)], 32),
                float(has_guard),
                _clip(len(getattr(c, "inheritance", [])), 8),
            ]

        def function_feature(fn: Any) -> List[float]:
            modifiers = [
                _name(m).lower() for m in getattr(fn, "modifiers", [])
            ]
            ext_calls = 0
            internal_calls = 0
            for node in getattr(fn, "nodes", []):
                for ir in getattr(node, "irs", []):
                    if is_external_ir(ir):
                        ext_calls += 1
                    elif type(ir).__name__ == "InternalCall":
                        internal_calls += 1

            visibility = getattr(fn, "visibility", "")
            return [
                float(visibility == "external"),
                float(visibility == "public"),
                float(visibility == "internal"),
                float(visibility == "private"),
                float(getattr(fn, "payable", False)),
                float(getattr(fn, "view", False)),
                float(getattr(fn, "pure", False)),
                float(any("nonreentrant" in m for m in modifiers)),
                _clip(len(getattr(fn, "parameters", [])), 8),
                _clip(len(getattr(fn, "returns", [])), 4),
                _clip(len(getattr(fn, "state_variables_read", [])), 16),
                _clip(len(getattr(fn, "state_variables_written", [])), 16),
                _clip(ext_calls, 8),
                _clip(internal_calls, 16),
                float(getattr(fn, "is_constructor", False)),
                float(
                    getattr(fn, "is_fallback", False)
                    or getattr(fn, "is_receive", False)
                ),
            ]

        def state_var_feature(var: Any) -> List[float]:
            type_str = str(getattr(var, "type", "")).lower()
            name_lower = _name(var).lower()
            return [
                float("mapping" in type_str),
                float("address" in type_str),
                float("uint" in type_str or "int" in type_str),
                float("bool" in type_str),
                _clip(read_count.get(state_variable_key(var), 0), 16),
                _clip(write_count.get(state_variable_key(var), 0), 16),
                float(
                    any(
                        token in name_lower
                        for token in (
                            "balance",
                            "deposit",
                            "share",
                            "credit",
                            "stake",
                        )
                    )
                ),
                float(getattr(var, "is_constant", False)),
            ]

        def call_site_feature(cs: Dict[str, Any]) -> List[float]:
            ir = cs["ir"]
            return [
                float(type(ir).__name__ == "HighLevelCall"),
                float(type(ir).__name__ == "LowLevelCall"),
                float(type(ir).__name__ == "Send"),
                float(type(ir).__name__ == "Transfer"),
                float(getattr(ir, "value", None) is not None),
                float(getattr(ir, "lvalue", None) is not None),
                float(cs["target_fn"] is not None),
                float(cs["dest_contract"] is not None),
            ]

        # ------------------------------------------------------------------
        # 7. Create HeteroData (with the full canonical schema)
        # ------------------------------------------------------------------
        data = HeteroData()

        # Every node type is always present (possibly with zero rows) so that
        # batches built from mixed contracts keep a uniform schema.
        node_rows = {
            "Contract": [contract_feature(c) for c in contracts],
            "Function": [function_feature(f) for f in functions],
            "StateVariable": [state_var_feature(v) for v in state_vars],
            "ExternalCallSite": [call_site_feature(cs) for cs in call_sites],
        }
        for node_type in NODE_TYPES:
            rows = node_rows[node_type]
            dim = NODE_FEATURE_DIMS[node_type]
            if rows:
                x = torch.tensor(rows, dtype=torch.float)
                assert x.size(1) == dim, (
                    f"{node_type} feature dim {x.size(1)} != declared {dim}"
                )
            else:
                x = torch.empty((0, dim), dtype=torch.float)
            data[node_type].x = x

        # Every edge type is always present (possibly empty) — see NODE_TYPES.
        for src_type, rel, dst_type in EDGE_TYPES:
            pairs = edge_pairs.get((src_type, rel, dst_type), [])
            if pairs:
                edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            data[src_type, rel, dst_type].edge_index = edge_index

        # Optional labels
        if function_labels:
            y = torch.zeros(len(functions), dtype=torch.long)
            for fn in functions:
                fid = function_id(fn)
                if fid in function_labels:
                    y[function_idx[id(fn)]] = int(function_labels[fid])
            data["Function"].y = y

        if graph_label is not None:
            data.y = torch.tensor([int(graph_label)], dtype=torch.long)

        meta = {
            "contracts": {id(c): i for i, c in enumerate(contracts)},
            "functions": {function_id(f): i for i, f in enumerate(functions)},
            "state_variables": {
                state_variable_key(v): i for i, v in enumerate(state_vars)
            },
            "call_sites": call_site_idx,
            # Display names, ordered by node index (for visualization/labels):
            "node_names": {
                "Contract": [_name(c) for c in contracts],
                "Function": [function_id(f) for f in functions],
                "StateVariable": [state_variable_key(v) for v in state_vars],
                "ExternalCallSite": [cs["id"] for cs in call_sites],
            },
        }

        return data, meta


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CrossContractReentrancyHGT(torch.nn.Module):
    """
    HGT encoder with two heads:
      - graph-level classifier: contract/protocol is vulnerable or not
      - edge-level classifier: a candidate CAN_REENTER edge is exploitable
    """

    def __init__(
        self,
        metadata: Tuple[List[str], List[Tuple[str, str, str]]],
        hidden_channels: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        num_classes: int = 2,
    ):
        super().__init__()

        self.lin_dict = torch.nn.ModuleDict()
        for node_type in metadata[0]:
            self.lin_dict[node_type] = torch.nn.LazyLinear(hidden_channels)

        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                HGTConv(
                    hidden_channels,
                    hidden_channels,
                    metadata,
                    heads=num_heads,
                )
            )

        self.graph_classifier = torch.nn.Linear(hidden_channels, num_classes)
        self.edge_classifier = torch.nn.Sequential(
            torch.nn.Linear(2 * hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels, 1),
        )

    def encode(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        x_dict = {
            key: self.lin_dict[key](value).relu()
            for key, value in x_dict.items()
        }

        for conv in self.convs:
            out_dict = conv(x_dict, edge_index_dict)
            # HGTConv only returns node types that are the destination of at
            # least one edge type (e.g. `Contract` when no INHERITS edges
            # exist). Carry any dropped types forward unchanged so deeper
            # layers can still use them as message sources.
            x_dict = {
                key: (out_dict[key] if key in out_dict else value).relu()
                for key, value in x_dict.items()
            }

        return x_dict

    def forward_graph(self, data: HeteroData) -> torch.Tensor:
        x_dict = self.encode(data.x_dict, data.edge_index_dict)
        function_x = x_dict.get("Function")
        if function_x is None or function_x.numel() == 0:
            raise RuntimeError("Graph has no Function nodes.")
        # Pool per graph: a PyG Batch carries a `batch` vector assigning each
        # Function node to its graph; a plain HeteroData has none and pools to
        # a single embedding.
        batch = getattr(data["Function"], "batch", None)
        if batch is None:
            graph_embedding = function_x.mean(dim=0, keepdim=True)
        else:
            # `ptr` (cumsum of per-graph node counts) yields the true graph
            # count even when a trailing graph has zero Function nodes, which
            # `batch.max() + 1` would undercount.
            ptr = getattr(data["Function"], "ptr", None)
            size = int(ptr.numel() - 1) if ptr is not None else int(batch.max()) + 1
            graph_embedding = global_mean_pool(function_x, batch, size=size)
        return self.graph_classifier(graph_embedding)

    def forward_edge(
        self,
        data: HeteroData,
        edge_type: Tuple[str, str, str] = ("Function", "CAN_REENTER", "Function"),
    ) -> torch.Tensor:
        x_dict = self.encode(data.x_dict, data.edge_index_dict)

        if edge_type not in data.edge_types:
            return torch.empty(0, dtype=torch.float, device=data.x_dict["Function"].device)

        edge_index = data[edge_type].edge_index
        src, dst = edge_index
        z = torch.cat(
            [x_dict["Function"][src], x_dict["Function"][dst]],
            dim=-1,
        )
        return self.edge_classifier(z).view(-1)


# ---------------------------------------------------------------------------
# Training skeleton
# ---------------------------------------------------------------------------

def train_graph_level(
    model: CrossContractReentrancyHGT,
    graphs: Iterable[HeteroData],
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
) -> float:
    import torch.nn.functional as F

    model.train()
    total_loss = 0.0

    for data in graphs:
        data = data.to(device)
        if not hasattr(data, "y"):
            continue

        optimizer.zero_grad()
        logits = model.forward_graph(data)
        loss = F.cross_entropy(logits, data.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss


def train_edge_level(
    model: CrossContractReentrancyHGT,
    graphs: Iterable[HeteroData],
    optimizer: torch.optim.Optimizer,
    edge_type: Tuple[str, str, str] = ("Function", "CAN_REENTER", "Function"),
    device: str = "cpu",
) -> float:
    import torch.nn.functional as F

    model.train()
    total_loss = 0.0

    for data in graphs:
        data = data.to(device)
        if edge_type not in data.edge_types:
            continue
        if not hasattr(data[edge_type], "edge_label"):
            continue

        optimizer.zero_grad()
        logits = model.forward_edge(data, edge_type)
        loss = F.binary_cross_entropy_with_logits(
            logits,
            data[edge_type].edge_label.float(),
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("target", help="Solidity file, project directory, or deployed address")
    parser.add_argument("--etherscan-api-key", default=None)
    parser.add_argument("--out", default="graph.pt")
    args = parser.parse_args()

    builder = CrossContractReentrancyGraphBuilder(
        args.target,
        etherscan_api_key=args.etherscan_api_key,
    )
    graph, meta = builder.build()
    torch.save(graph, args.out)

    print("Saved graph to", args.out)
    print("Node types:", graph.node_types)
    print("Edge types:", graph.edge_types)
    for node_type in graph.node_types:
        print(node_type, graph[node_type].x.shape)
    for edge_type in graph.edge_types:
        print(edge_type, graph[edge_type].edge_index.shape)