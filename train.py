# train.py
import torch
import compat  # noqa: F401  # must precede torch_geometric imports
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from xreentrancy_graph import (
    CrossContractReentrancyGraphBuilder,
    CrossContractReentrancyHGT,
)

paths = [
    ("contracts/Vault.sol", 1),            # vulnerable
    ("contracts/SafeVault.sol", 0),        # safe
    ("contracts/MilestoneEscrow.sol", 1),  # complex, vulnerable release path
    # ... more
]

graphs = []
for path, label in paths:
    builder = CrossContractReentrancyGraphBuilder(path)
    g, _ = builder.build(graph_label=label)
    graphs.append(g)

loader = DataLoader(graphs, batch_size=4, follow_batch=["Function"])

metadata = graphs[0].metadata()
model = CrossContractReentrancyHGT(metadata, hidden_channels=64)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(50):
    total = 0.0
    for batch in loader:
        opt.zero_grad()
        logits = model.forward_graph(batch)
        loss = F.cross_entropy(logits, batch.y.view(-1))
        loss.backward()
        opt.step()
        total += loss.item()
    print(f"epoch {epoch:3d}  loss {total/len(loader):.4f}")