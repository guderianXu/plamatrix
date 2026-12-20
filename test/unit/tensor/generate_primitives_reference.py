"""Regenerate only primitives_reference.h using PyTorch; no build dependency on PyTorch."""
from pathlib import Path
import torch

torch.manual_seed(173)
a = torch.randn(2, 5, 5, dtype=torch.float64) + 5 * torch.eye(5, dtype=torch.float64)
a[0, 0, 0] = 0  # Force a nontrivial row pivot.
b = torch.randn(1, 5, 3, dtype=torch.float64)
x, info = torch.linalg.solve_ex(a, b)
assert info.eq(0).all()
lines = ["#pragma once", "// PyTorch seed 173; reproduce with generate_primitives_reference.py.",
         "namespace tensor_reference", "{"]
for name, tensor in [("solve_a", a), ("solve_b", b), ("solve_x", x)]:
    lines.append(f"    inline constexpr double {name}[] =")
    lines.append("    {")
    flat = tensor.flatten().tolist()
    for offset in range(0, len(flat), 4):
        lines.append("        " + ", ".join(f"{v:.17g}" for v in flat[offset:offset+4]) + ",")
    lines.append("    };")
lines.append("}")
Path(__file__).with_name("primitives_reference.h").write_text("\n".join(lines)+"\n", encoding="utf-8")
print("Generated reference with", torch.__version__)
