# qiskit-add-swap

[![PyPI](https://img.shields.io/badge/PyPI-v0.1.0-blue)](https://pypi.org/project/qiskit-add-swap/)
![Python Version](https://img.shields.io/badge/python-3.11+-blue)
![Rust Version](https://img.shields.io/badge/rust-1.85+-orange)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2612.49906-b31b1b.svg)](https://arxiv.org/abs/2612.49906)

`qiskit-add-swap` is a Qiskit plugin for SWAP router and layout search, written in Rust with a Python binding. Compared to other routers, it takes into account physical coupler error on a QPU, which gate (or blocks of gates) commute and recursively solving the qubit-routing problem.

The package offers three transpiler passes, which also plug into Qiskit's preset pass managers:
- `AddSwap` for performing qubit-routing (also known as swap routing).
- `AddSwapLayout` for finding good initial layout for qubit-routing phase.
- `AddSwapPostLayout`, a post-layout pass to map the routed circuit to the device with the least estimated error.


## Benchmarks

![SWAP count and estimated error of SABRE, TKET and MQT QMAP relative to this package, on five suites of circuits](https://raw.githubusercontent.com/mitra-subhadip/qiskit-add-swap/main/docs/benchmarks.png)

## Quick start

To install the package

```bash
pip install qiskit-add-swap
```

Importing `qiskit_add_swap` is not required as installing the package automatically registers the "add_swap" stages for the Qiskit's transpiler.

```python
from qiskit import QuantumCircuit, transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

circuit = QuantumCircuit(12)
# Add gates to your quantum circuit

# A 5x5 QPU device for simulation example.
backend = GenericBackendV2(25, coupling_map=CouplingMap.from_grid(5, 5), seed=0)

routed = transpile(
    circuit,
    backend,
    layout_method="add_swap",
    routing_method="add_swap",
    seed_transpiler=0,
)
print(routed.count_ops())
```

This simple example compiles a your quantum circuit for a grid. You can compare it with Qiskit's default layout and routing, SABRE.

```python
sabre = transpile(circuit, backend, seed_transpiler=0)

print(routed.count_ops()["cx"], sabre.count_ops()["cx"])
```

## Adding it as a Pass Manager

The passes can also be used on their own in a pass manager.

```python
from qiskit_add_swap import AddSwap, AddSwapLayout, AddSwapPostLayout

# For swap routing
AddSwap(backend.target, seed=0, trials=4, depth_weight=0.05, commutation="blocks", merge=True)

# For layout search
AddSwapLayout(backend.target, seed=0, searches=5)

# For postlayout search.
AddSwapPostLayout(backend.target, seed=0)
```

The plugins fit Qiskit's preset pass managers like its default stages.


# Community

## Reporting Bugs & Issues
The list of existing issues can be found [here](https://github.com/mitra-subhadip/qiskit-add-swap/issues). If you do not find a related issue, please open a new [Issue](https://github.com/mitra-subhadip/qiskit-add-swap/issues/new) on GitHub. Questions and suggestions for new features or improvements are welcome there too.

## Contributing
Currently we do not accept community PR contributions to `qiskit-add-swap`.

## Citing qiskit-add-swap
If you use `qiskit-add-swap` in your research, please cite our paper, [Look before you SWAP](https://arxiv.org/abs/2612.49906).

```bibtex
@misc{goel2026look,
  title         = {Look before you SWAP},
  author        = {Goel, Mayank and Khan, Maaz and Mitra, Subhadip},
  year          = {2026},
  eprint        = {2612.49906},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2612.49906}
}
```

## License
`qiskit-add-swap` is developed by Mayank Goel, Maaz Khan and Subhadip Mitra, and released under the [MIT License](LICENSE).
