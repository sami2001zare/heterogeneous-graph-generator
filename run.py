# run.py
import torch
import compat  # noqa: F401  # must precede torch_geometric imports
from xreentrancy_graph import (
    CrossContractReentrancyGraphBuilder,
    CrossContractReentrancyHGT,
)

def summarize(data):
    print("Node types :", data.node_types)
    print("Edge types :", data.edge_types)
    print()
    for nt in data.node_types:
        print(f"  {nt:18s} x={tuple(data[nt].x.shape)}")
    print()
    for et in data.edge_types:
        ei = data[et].edge_index
        print(f"  {et[0]:16s} -{et[1]:20s}-> {et[2]:16s}  edges={ei.shape[1]}")

if __name__ == "__main__":
    builder = CrossContractReentrancyGraphBuilder("contracts/Vault.sol")
    data, meta = builder.build(graph_label=1)

    summarize(data)

    # Quick check: did any CAN_REENTER edges fire?
    if ("Function", "CAN_REENTER", "Function") in data.edge_types:
        ei = data[("Function", "CAN_REENTER", "Function")].edge_index
        func_names = {i: name for name, i in meta["functions"].items()}
        print("\nCAN_REENTER edges:")
        for src, dst in ei.t().tolist():
            print(f"  {func_names[src]}  ->  {func_names[dst]}")
    else:
        print("\nNo CAN_REENTER edges detected.")

    # Forward pass through the model
    metadata = data.metadata()
    model = CrossContractReentrancyHGT(metadata, hidden_channels=32)
    logits = model.forward_graph(data)
    print("\nModel forward logits:", logits)