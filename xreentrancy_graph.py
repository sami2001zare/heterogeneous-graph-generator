"""
xreentrancy_graph.py

Structural heterogeneous graph builder for cross-contract reentrancy.

This implements the base schema:
  Nodes: Contract, Function, StateVariable, ExternalCallSite,
         ExternalTarget (synthetic sink for unresolved / out-of-scope calls)
  Edges: HAS_FUNCTION, HAS_STATE, INHERITS, CALLS_INTERNAL,
         HAS_MODIFIER, HAS_EXTERNAL_CALL, CALLS, CALLS_UNKNOWN, READS,
         WRITES, INTERFERES, CAN_REENTER (Function->Function and
         Function->ExternalTarget for external re-entry targets:
         unknown/attacker destination or a known callee without
         overlapping state — gated on reading the deferred state before
         the call), DEFERRED_UPDATE

``build()`` can additionally run Slither's reentrancy detectors to attach
distant supervision (``meta["weak"]``): a weak graph label, per-detector
counts, the flagged victim functions, and weak labels for every derived
CAN_REENTER edge — used by ``evaluate_derivation.py`` as a baseline.

It does NOT yet model:
  - deployed contract instance / proxy storage context
  - callback routing through intermediaries beyond one external candidate
    per call site (e.g. ERC-777 hooks via arbitrary hops)
  - temporal feasibility / transaction trace constraints
  - read-only reentrancy without state writes
  - whole-protocol transitive closure
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

import compat  # noqa: F401  # must precede torch_geometric imports
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, global_mean_pool
from slither import Slither

_EXTERNAL_IR_NAMES = {"HighLevelCall", "LowLevelCall", "Send", "Transfer"}


def _patch_slither_tuple_unpack() -> None:
    """Work around a Slither IR bug that aborts tuple-destructuring
    assignments whose RHS is not a tuple — e.g. ``(bool success, ) =
    recipient.call.value(x)("")`` in reentrancy_bonus.sol /
    reentrancy_cross_function.sol: ``_post_assignement_operation``
    asserts ``isinstance(right, TupleVariable)`` and raises bare
    AssertionError. Fall back to a single direct assignment when exactly
    one tuple slot is filled (the common ``(bool x, ) = <bool call>``
    shape on old ABIs)."""
    try:
        from slither.visitors.slithir import expression_to_slithir as e2s
    except Exception:  # pragma: no cover - Slither layout drift
        return
    if getattr(e2s.ExpressionToSlithIR, "_hgg_tuple_fallback", False):
        return
    original = e2s.ExpressionToSlithIR._post_assignement_operation

    def patched(self: Any, expression: Any) -> None:
        # Peek at the child values WITHOUT consuming them: ``get()`` deletes
        # the context entry (memory optimization), so reading before deciding
        # and then falling through to the original would raise KeyError.
        left_expr = expression.expression_left
        right_expr = expression.expression_right
        lval = left_expr.context.get(e2s.key) if left_expr is not None else None
        rval = right_expr.context.get(e2s.key) if right_expr is not None else None
        if (
            isinstance(lval, list)
            and rval is not None
            and not isinstance(rval, (list, e2s.TupleVariable))
        ):
            slots = [item for item in lval if item is not None]
            if (
                len(slots) == 1
                and expression.type
                and expression.expression_return_type
            ):
                e2s.get(left_expr)   # consume, mirroring the original flow
                right = e2s.get(right_expr)
                operation = e2s.convert_assignment(
                    slots[0],
                    right,
                    expression.type,
                    expression.expression_return_type,
                )
                operation.set_expression(expression)
                self._result.append(operation)
                e2s.set_val(expression, None)
                return
        original(self, expression)

    e2s.ExpressionToSlithIR._post_assignement_operation = patched
    e2s.ExpressionToSlithIR._hgg_tuple_fallback = True


_patch_slither_tuple_unpack()

# Canonical graph schema. Every graph produced by ``build()`` contains ALL of
# these node and edge types (empty tensors when the graph has none), so that
# graphs can be batched together and consumed by a model built from any
# graph's metadata:
#   * ``torch_geometric.data.Batch`` only preserves stores that exist in the
#     FIRST graph of a batch — a missing store would silently drop another
#     graph's edges (e.g. CAN_REENTER) or nodes.
#   * ``HGTConv`` fixes its edge-type parameterization from the metadata it
#     was constructed with — an unseen edge type raises KeyError.
NODE_TYPES = ("Contract", "Function", "StateVariable", "ExternalCallSite", "ExternalTarget")

EDGE_TYPES = (
    ("Contract", "HAS_FUNCTION", "Function"),
    ("Contract", "HAS_STATE", "StateVariable"),
    ("Contract", "INHERITS", "Contract"),
    ("Function", "CALLS_INTERNAL", "Function"),
    ("Function", "HAS_MODIFIER", "Function"),
    ("Function", "HAS_EXTERNAL_CALL", "ExternalCallSite"),
    ("ExternalCallSite", "CALLS", "Function"),
    ("ExternalCallSite", "CALLS_UNKNOWN", "ExternalTarget"),
    ("Function", "READS", "StateVariable"),
    ("Function", "WRITES", "StateVariable"),
    ("Function", "INTERFERES", "Function"),
    ("Function", "CAN_REENTER", "Function"),
    ("Function", "CAN_REENTER", "ExternalTarget"),
    ("ExternalCallSite", "DEFERRED_UPDATE", "StateVariable"),
)

# Feature dimensions returned by the per-node feature functions in ``build``.
NODE_FEATURE_DIMS = {
    "Contract": 6,
    "Function": 16,
    "StateVariable": 8,
    "ExternalCallSite": 8,
    "ExternalTarget": 2,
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


def destination_key(ir: Any, node: Any) -> str:
    """Readable identity of an unresolved call destination.

    ``Send``/``Transfer`` expose their recipient as a ``TMP_*`` temporary;
    resolve it through the op that defines the temporary (e.g. a
    ``TypeConversion`` of ``msg.sender``) so external-target nodes get
    meaningful names instead of ``TMP_3``.
    """
    dest = getattr(ir, "destination", None)
    if dest is None:
        return "<external>"

    text = str(dest)
    if text.startswith("TMP_") or "object at 0x" in text:
        for other in getattr(node, "irs", []):
            if getattr(other, "lvalue", None) is not dest:
                continue
            for attr in ("variable", "rvalue"):
                val = getattr(other, attr, None)
                if val is None:
                    continue
                candidate = str(val)
                if "object at 0x" not in candidate and not candidate.startswith("TMP_"):
                    text = candidate
                    break
            if not text.startswith("TMP_") and "object at 0x" not in text:
                break

    text = " ".join(text.split())
    if not text or "object at 0x" in text:
        return f"<{call_type_name(ir)}>"
    return text[:80]


# Destinations whose *runtime* target is the caller (i.e. the attacker)
# regardless of the static type the call was cast to: `Bank(msg.sender).x()`
# calls whatever the attacker deployed, not the local `Bank` copy.
ATTACKER_DESTINATIONS = ("msg.sender", "tx.origin")


def reachable_state_writes_after(
    start_node: Any,
    modifier_users: Optional[Dict[int, List[Any]]] = None,
) -> Dict[str, Any]:
    """
    Approximate 'effect after interaction': collect state-variable writes
    reachable from the call-site node in the intra-procedural CFG.

    When the walk reaches a modifier's ``_`` placeholder, the body of every
    function using that modifier runs next — ``modifier_users`` maps
    ``id(modifier) -> [functions]`` and those functions' nodes join the walk.
    This is what attributes a call inside a modifier to the state the
    modified function writes afterwards (modifier bodies run first).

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

        if modifier_users and str(getattr(node, "type", "")).endswith(
            "PLACEHOLDER"
        ):
            owner = getattr(node, "function", None) or getattr(
                start_node, "function", None
            )
            for user in modifier_users.get(id(owner), []):
                stack.extend(
                    un for un in getattr(user, "nodes", []) if un not in visited
                )

        stack.extend(getattr(node, "sons", []))

    return writes


def _modifier_invocations(node: Any, modifier_ids: set) -> List[Any]:
    """Modifier functions invoked by statements in ``node``."""
    out: List[Any] = []
    for ir in getattr(node, "irs", []):
        target = getattr(ir, "function", None)
        if target is not None and id(target) in modifier_ids:
            out.append(target)
    return out


def _placeholder_node(modifier: Any) -> Any:
    for node in reversed(list(getattr(modifier, "nodes", []))):
        if str(getattr(node, "type", "")).endswith("PLACEHOLDER"):
            return node
    return None


def reachable_state_reads_before(
    start_node: Any,
    modifier_users: Optional[Dict[int, List[Any]]] = None,
) -> Dict[str, Any]:
    """
    State-variable reads that can execute before ``start_node``.

    Mirror image of :func:`reachable_state_writes_after`, used to gate the
    ExternalTarget form of CAN_REENTER the way Slither's eth/no-eth
    detectors do (read-then-written): a classic reentrancy reads state
    before the external call and writes it afterwards.

      * walk CFG predecessors within the current function graph;
      * reaching the entry of a *modifier* graph jumps to every user
        function's node invoking that modifier (the modifier body runs
        inside the user's execution);
      * passing a node that invokes modifiers also walks each modifier's
        graph backward from its ``_`` placeholder.

    Returns: {state_variable_key: read_node}
    """
    modifier_ids = set(modifier_users) if modifier_users else set()
    reads: Dict[str, Any] = {}
    visited: set = set()
    preds_cache: Dict[int, Dict[Any, List[Any]]] = {}
    inv_cache: Dict[Tuple[int, int], List[Any]] = {}
    ph_cache: Dict[int, Any] = {}

    def preds_of(ctx: Any) -> Dict[Any, List[Any]]:
        key = id(ctx)
        if key not in preds_cache:
            table: Dict[Any, List[Any]] = defaultdict(list)
            for node in getattr(ctx, "nodes", []):
                for son in getattr(node, "sons", []):
                    table[son].append(node)
            preds_cache[key] = table
        return preds_cache[key]

    def invocations_of(user: Any, mod_id: int) -> List[Any]:
        key = (id(user), mod_id)
        if key not in inv_cache:
            inv_cache[key] = [
                node
                for node in getattr(user, "nodes", [])
                if any(
                    id(target) == mod_id
                    for target in _modifier_invocations(node, modifier_ids)
                )
            ]
        return inv_cache[key]

    start_fn = getattr(start_node, "function", None)
    stack: List[Tuple[Any, Any]] = [(start_fn, start_node)]

    while stack:
        ctx, node = stack.pop()
        if node is None or (id(ctx), id(node)) in visited:
            continue
        visited.add((id(ctx), id(node)))

        for var in getattr(node, "state_variables_read", []):
            reads[state_variable_key(var)] = node

        predecessors = preds_of(ctx).get(node, [])
        if predecessors:
            stack.extend((ctx, pred) for pred in predecessors)
        elif ctx is not None and id(ctx) in modifier_ids:
            # Left a modifier graph at its entry: the modifier was invoked
            # from each user function — continue the backward walk there.
            for user in modifier_users.get(id(ctx), []):  # type: ignore[union-attr]
                stack.extend(
                    (user, invocation)
                    for invocation in invocations_of(user, id(ctx))
                )

        if modifier_ids:
            for target in _modifier_invocations(node, modifier_ids):
                key = id(target)
                if key not in ph_cache:
                    ph_cache[key] = _placeholder_node(target)
                placeholder = ph_cache[key]
                if placeholder is not None:
                    stack.append((target, placeholder))

    return reads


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
        # Sandbox solc shim: let `solc --version` report the pragma-matched
        # compiler (a native solc on PATH ignores this variable).
        if os.path.isfile(target):
            os.environ["HGG_SOLC_TARGET"] = os.path.abspath(target)
        else:
            os.environ.pop("HGG_SOLC_TARGET", None)
        self.slither = Slither(target, **kwargs)
        self.contracts = [
            contract
            for compilation_unit in self.slither.compilation_units
            for contract in compilation_unit.contracts
        ]

    def _collect_weak_labels(self) -> Dict[str, Any]:
        """Run Slither's reentrancy detectors for distant supervision.

        Strict detectors (``reentrancy-eth``, ``reentrancy-no-eth``) define
        the weak graph label and victim set; the benign/events detectors are
        recorded for information only. Detector failures never break graph
        building — they are reported under ``errors``.
        """
        from slither.detectors.reentrancy.reentrancy_eth import ReentrancyEth
        from slither.detectors.reentrancy.reentrancy_read_before_write import (
            ReentrancyReadBeforeWritten,
        )
        from slither.detectors.reentrancy.reentrancy_benign import ReentrancyBenign
        from slither.detectors.reentrancy.reentrancy_events import ReentrancyEvent

        strict_classes = (ReentrancyEth, ReentrancyReadBeforeWritten)
        detectors = (
            (ReentrancyEth, "reentrancy-eth"),
            (ReentrancyReadBeforeWritten, "reentrancy-no-eth"),
            (ReentrancyBenign, "reentrancy-benign"),
            (ReentrancyEvent, "reentrancy-events"),
        )

        counts: Dict[str, int] = {arg: 0 for _, arg in detectors}
        findings: List[Dict[str, Any]] = []
        victims: set = set()
        errors: List[str] = []
        strict_ran = False

        for compilation_unit in self.slither.compilation_units:
            for cls, arg in detectors:
                try:
                    det = cls(compilation_unit, self.slither, logger=None)
                    det.detect()  # populates per-node reentrancy context
                    structured = det.find_reentrancies()
                except Exception as exc:  # noqa: BLE001 — degrade, never crash
                    errors.append(f"{arg}: {type(exc).__name__}: {exc}")
                    continue
                if cls in strict_classes:
                    strict_ran = True
                seen = set()
                for key, values in structured.items():
                    fn = getattr(key, "function", None)
                    if fn is None:
                        continue
                    fid = function_id(fn)
                    seen.add(fid)
                    variables = sorted(
                        {
                            state_variable_key(v.variable)
                            for v in values
                            if getattr(v, "variable", None) is not None
                        }
                    )
                    findings.append(
                        {"detector": arg, "function": fid, "variables": variables}
                    )
                    if cls in strict_classes:
                        victims.add(fid)
                counts[arg] += len(seen)

        graph_label: Optional[int]
        if victims:
            graph_label = 1
        elif strict_ran:
            graph_label = 0
        else:
            graph_label = None  # strict detectors failed — unknown, not safe

        return {
            "graph_label": graph_label,
            "detectors": counts,
            "victims": sorted(victims),
            "findings": findings,
            "errors": errors,
        }

    def build(
        self,
        function_labels: Optional[Dict[str, int]] = None,
        graph_label: Optional[int] = None,
        broaden_unresolved_calls_to_contract: bool = True,
        weak_labels: bool = True,
    ) -> Tuple[HeteroData, Dict[str, Any]]:
        # ------------------------------------------------------------------
        # 0. Distant supervision (Slither reentrancy detectors)
        # ------------------------------------------------------------------
        weak = self._collect_weak_labels() if weak_labels else None
        weak_victims = set(weak["victims"]) if weak else set()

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
            # Modifiers are Function nodes too: their bodies host call sites
            # (e.g. a `Bank(msg.sender)` guard call) that run in the context
            # of every function using the modifier, and HAS_MODIFIER needs
            # the modifier itself as an edge target.
            for fn in list(getattr(contract, "functions", [])) + list(
                getattr(contract, "modifiers", [])
            ):
                if id(fn) not in seen_functions:
                    seen_functions.add(id(fn))
                    functions.append(fn)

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

        # id(modifier) -> functions using it: a call inside a modifier
        # executes in the context of every one of those functions.
        modifier_users: Dict[int, List[Any]] = defaultdict(list)
        for fn in functions:
            for mod in getattr(fn, "modifiers", []):
                modifier_users[id(mod)].append(fn)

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
                            "dest_key": destination_key(ir, node),
                            "dest_contract": dest_contract,
                            "target_name": target_name,
                            "target_fn": target_fn,
                        }
                    )

        call_site_idx = {cs["id"]: i for i, cs in enumerate(call_sites)}

        # Synthetic external targets for call sites whose destination is
        # unresolved or outside the analyzed code (keyed by destination
        # expression / contract name, in first-seen order).
        external_targets: List[str] = []
        external_target_idx: Dict[str, int] = {}
        external_target_counts: Dict[str, int] = defaultdict(int)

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

        # Function -> its modifiers: execution context. A modifier's call
        # sites belong to every function that uses the modifier.
        for fn in functions:
            for mod in getattr(fn, "modifiers", []):
                if id(fn) in function_idx and id(mod) in function_idx:
                    add_edge(
                        "Function",
                        "HAS_MODIFIER",
                        "Function",
                        function_idx[id(fn)],
                        function_idx[id(mod)],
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
            else:
                # Unresolved or out-of-scope destination (e.g. msg.sender,
                # an address parameter, or a contract we don't index):
                # point at a synthetic ExternalTarget node instead of
                # dead-ending the call site.
                key = (
                    cs["dest_contract"]
                    if cs["dest_contract"]
                    else cs["dest_key"]
                )
                if key not in external_target_idx:
                    external_target_idx[key] = len(external_targets)
                    external_targets.append(key)
                external_target_counts[key] += 1
                cs["target_key"] = key  # used by the CAN_REENTER derivation
                add_edge(
                    "ExternalCallSite",
                    "CALLS_UNKNOWN",
                    "ExternalTarget",
                    cs_idx,
                    external_target_idx[key],
                )

            # A call cast onto msg.sender/tx.origin keeps its static CALLS
            # edge, but the *runtime* destination is the caller — expose it
            # as an unknown target too so the derivation can treat it as an
            # attacker-controlled re-entry candidate.
            if "target_key" not in cs and cs["dest_key"] in ATTACKER_DESTINATIONS:
                key = cs["dest_key"]
                if key not in external_target_idx:
                    external_target_idx[key] = len(external_targets)
                    external_targets.append(key)
                external_target_counts[key] += 1
                cs["target_key"] = key
                add_edge(
                    "ExternalCallSite",
                    "CALLS_UNKNOWN",
                    "ExternalTarget",
                    cs_idx,
                    external_target_idx[key],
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
        # can_reenter_labels[i] is the weak label for CAN_REENTER edge i
        # (1 = Slither's reentrancy-eth/no-eth also flags the victim).
        can_reenter_labels: List[int] = []
        can_reenter_et_labels: List[int] = []

        # Reverse intra-contract call graph: target -> callers, for
        # cross-function attribution — F calls G, G owns the external call
        # site, and F's state is mid-update while it runs (reentrancy_bonus:
        # getFirstWithdrawalBonus -> withdrawReward -> recipient.call).
        internal_callers: Dict[int, List[Tuple[Any, Any]]] = defaultdict(list)
        for fn in functions:
            for node in getattr(fn, "nodes", []):
                for ir in getattr(node, "irs", []):
                    if type(ir).__name__ in (
                        "InternalCall",
                        "InternalHighLevelCall",
                        "InternalLibraryCall",
                    ):
                        target = getattr(ir, "function", None)
                        if target is not None and id(target) != id(fn):
                            internal_callers[id(target)].append((fn, node))

        function_from_id = {id(f): f for f in functions}
        deferred_memo: Dict[int, Dict[str, Any]] = {}
        reads_memo: Dict[int, Dict[str, Any]] = {}

        def deferred_after(node: Any) -> Dict[str, Any]:
            key = id(node)
            if key not in deferred_memo:
                deferred_memo[key] = reachable_state_writes_after(
                    node, modifier_users
                )
            return deferred_memo[key]

        def reads_before(node: Any) -> Dict[str, Any]:
            key = id(node)
            if key not in reads_memo:
                reads_memo[key] = reachable_state_reads_before(
                    node, modifier_users
                )
            return reads_memo[key]

        for cs in call_sites:
            deferred_writes = deferred_after(cs["node"])

            # (victims, effective deferred writes, effective prior reads)
            # contexts where this call site can re-enter:
            #   1. the owner itself (call site in a function) or every user
            #      of the modifier containing it;
            #   2. cross-function: callers of the owner via internal calls,
            #      accumulated along the reverse call chain.
            contexts: List[Tuple[List[Any], Dict[str, Any], Dict[str, Any]]] = []
            if deferred_writes:
                owner_victims = modifier_users.get(id(cs["owner"])) or [cs["owner"]]
                contexts.append(
                    (owner_victims, deferred_writes, reads_before(cs["node"]))
                )

            propagated: Dict[int, Tuple[set, set]] = {}
            if internal_callers:
                start_id = id(cs["owner"])
                if start_id in internal_callers:
                    frontier: List[int] = [start_id]
                    best: Dict[int, Tuple[set, set]] = {
                        start_id: (set(deferred_writes), set(reads_before(cs["node"])))
                    }
                    while frontier:
                        nxt: List[int] = []
                        for gid in frontier:
                            d_acc, r_acc = best[gid]
                            for caller, cnode in internal_callers.get(gid, []):
                                if id(caller) not in function_idx:
                                    continue
                                d_new = set(d_acc) | set(deferred_after(cnode))
                                r_new = set(r_acc) | set(reads_before(cnode))
                                prev = best.get(id(caller))
                                if prev is not None and prev[0] >= d_new and prev[1] >= r_new:
                                    continue
                                if prev is not None:
                                    d_new |= prev[0]
                                    r_new |= prev[1]
                                best[id(caller)] = (d_new, r_new)
                                nxt.append(id(caller))
                        frontier = nxt
                    propagated = {
                        gid: (d, r)
                        for gid, (d, r) in best.items()
                        if gid != start_id and d
                    }

            if not contexts and not propagated:
                continue

            # DEFERRED_UPDATE: effects-after-interaction — every call site
            # with post-call state writes gets an edge per written variable,
            # independent of whether a re-entry candidate is known.
            cs_idx = call_site_idx[cs["id"]]
            emitted_deferred: set = set()
            for var_key in deferred_writes:
                if var_key in state_var_idx:
                    add_edge(
                        "ExternalCallSite",
                        "DEFERRED_UPDATE",
                        "StateVariable",
                        cs_idx,
                        state_var_idx[var_key],
                    )
                emitted_deferred.add(var_key)

            candidates: List[Any] = []
            if cs["target_fn"] is not None:
                candidates = [cs["target_fn"]]
            elif cs["dest_contract"] in functions_by_contract:
                candidates = functions_by_contract[cs["dest_contract"]]
            if cs["dest_key"] in ATTACKER_DESTINATIONS:
                # Bank(msg.sender): the runtime destination is the attacker,
                # not the statically resolved function.
                candidates = []

            resolved = list(contexts)
            for cid, (d_eff, r_eff) in propagated.items():
                resolved.append(([function_from_id[cid]], d_eff, r_eff))

            for victims, d_eff, r_eff in resolved:
                # propagate caller-side writes into the deferred-update edges
                for var_key in set(d_eff) - emitted_deferred:
                    if var_key in state_var_idx:
                        add_edge(
                            "ExternalCallSite",
                            "DEFERRED_UPDATE",
                            "StateVariable",
                            cs_idx,
                            state_var_idx[var_key],
                        )
                    emitted_deferred.add(var_key)

                # (A) Known re-entry candidate whose state overlaps the
                # effective deferred writes → Function->Function edge.
                emitted = False
                for target_fn in candidates:
                    if id(target_fn) not in function_idx:
                        continue

                    target_vars = set()
                    for var in list(
                        getattr(target_fn, "state_variables_read", [])
                    ) + list(getattr(target_fn, "state_variables_written", [])):
                        target_vars.add(state_variable_key(var))

                    overlap = set(d_eff.keys()) & target_vars
                    if not overlap:
                        continue

                    emitted = True
                    target_idx = function_idx[id(target_fn)]
                    for victim in victims:
                        add_edge(
                            "Function",
                            "CAN_REENTER",
                            "Function",
                            function_idx[id(victim)],
                            target_idx,
                        )
                        can_reenter_labels.append(
                            1 if function_id(victim) in weak_victims else 0
                        )

                # (B) No in-graph candidate overlapped the deferred writes:
                # the external destination itself is the re-entry candidate —
                # the classic pattern (external call, then state update; the
                # callee or attacker re-enters). Covers unknown destinations
                # (msg.sender, an address parameter) *and* known callees whose
                # own state does not overlap (an ERC20 token calling back —
                # Slither's read-then-written semantics). Gated on a read of
                # the deferred state before the call, mirroring Slither's
                # eth/no-eth read-prior criterion, so write-only-after
                # functions (their "benign" class) stay unflagged.
                if not emitted:
                    target_key = cs.get("target_key")
                    fresh_key = target_key is None
                    if fresh_key and cs["dest_contract"]:
                        target_key = cs["dest_contract"]
                    if target_key is not None and (set(d_eff) & set(r_eff)):
                        if target_key not in external_target_idx:
                            external_target_idx[target_key] = len(external_targets)
                            external_targets.append(target_key)
                        if fresh_key:
                            external_target_counts[target_key] += 1
                        cs["target_key"] = target_key
                        for victim in victims:
                            add_edge(
                                "Function",
                                "CAN_REENTER",
                                "ExternalTarget",
                                function_idx[id(victim)],
                                external_target_idx[target_key],
                            )
                            can_reenter_et_labels.append(
                                1 if function_id(victim) in weak_victims else 0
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

        def external_target_feature(key: str, count: int) -> List[float]:
            return [
                _clip(count, 16),
                float("msg.sender" in key or "tx.origin" in key),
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
            "ExternalTarget": [
                external_target_feature(key, external_target_counts[key])
                for key in external_targets
            ],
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
                "ExternalTarget": list(external_targets),
            },
            # Distant supervision from Slither's reentrancy detectors
            # (None when weak_labels=False). "can_reenter_edge_labels" is
            # parallel to the CAN_REENTER Function->Function edge_index
            # columns; "can_reenter_et_labels" is parallel to the
            # CAN_REENTER Function->ExternalTarget columns.
            "weak": (
                {
                    **weak,
                    "can_reenter_edge_labels": can_reenter_labels,
                    "can_reenter_et_labels": can_reenter_et_labels,
                }
                if weak is not None
                else None
            ),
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
    # Save data + metadata together so node names and weak labels travel
    # with the artifact (visualize.py accepts both this and bare HeteroData).
    torch.save({"data": graph, "meta": meta}, args.out)

    print("Saved graph to", args.out)
    print("Node types:", graph.node_types)
    print("Edge types:", graph.edge_types)
    for node_type in graph.node_types:
        print(node_type, graph[node_type].x.shape)
    for edge_type in graph.edge_types:
        print(edge_type, graph[edge_type].edge_index.shape)
    weak = meta.get("weak")
    if weak:
        print(
            "Weak labels (Slither):",
            f"graph_label={weak['graph_label']}",
            f"detectors={weak['detectors']}",
            f"CAN_REENTER edge labels={weak['can_reenter_edge_labels']}",
            f"CAN_REENTER->ExternalTarget labels={weak['can_reenter_et_labels']}",
        )