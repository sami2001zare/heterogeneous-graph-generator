"""Version-compatibility shims.

Import this module before any ``torch_geometric`` import.
"""

import torch

# torch >= 2.16 removed the public ``torch.jit.script`` entry point, but
# torch-geometric 2.8.x still calls it while importing ``torch_geometric.nn``
# (it scripts a couple of dataclasses). TorchScript is not needed for eager
# execution, so an identity decorator is a safe substitute.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda obj, *args, **kwargs: obj  # type: ignore[attr-defined]
