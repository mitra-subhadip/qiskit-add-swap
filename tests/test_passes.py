import math
from unittest import mock

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CXGate, QFTGate, SXGate
from qiskit.converters import circuit_to_dag
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, random_unitary
from qiskit.transpiler import (
    CouplingMap,
    InstructionProperties,
    PassManager,
    QubitProperties,
    StagedPassManager,
    Target,
)
from qiskit.transpiler.passes import (
    ApplyLayout,
    CheckMap,
    Collect2qBlocks,
    ConsolidateBlocks,
    SetLayout,
    UnitarySynthesis,
)
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_add_swap import AddSwap, AddSwapLayout, AddSwapPostLayout, _core
from qiskit_add_swap.passes import _carriers, _settled_error, _units


def random_circuit(num_qubits, layers, seed):
    """Build layers of CZ or CP gates on random pairs, with RZ and SX gates."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(num_qubits)
    for layer in range(layers):
        order = rng.permutation(num_qubits).tolist()
        for a, b in zip(order[::2], order[1::2], strict=False):
            if rng.random() < 0.5:
                qc.cz(a, b)
            else:
                qc.cp(rng.random(), a, b)
        for q in range(num_qubits):
            qc.rz(rng.random(), q)
            if rng.random() < 0.3:
                qc.sx(q)
        if layer == layers // 2:
            qc.barrier()
    return qc


def route(circuit, coupling_map, routing_pass):
    pm = PassManager(
        [SetLayout(list(range(circuit.num_qubits))), ApplyLayout(), routing_pass]
    )
    routed = pm.run(circuit)
    check = CheckMap(coupling_map)
    check(routed)
    assert check.property_set["is_swap_mapped"]
    return routed


def equivalent(routed, original):
    return Operator.from_circuit(routed).equiv(Operator(original))


@pytest.mark.parametrize("commutation", ["blocks", "gates", False])
@pytest.mark.parametrize("seed", range(3))
def test_routing_preserves_the_unitary(seed, commutation):
    coupling_map = CouplingMap.from_line(7)
    circuit = random_circuit(7, 6, seed)
    routed = route(
        circuit, coupling_map, AddSwap(coupling_map, seed=seed, commutation=commutation)
    )
    assert equivalent(routed, circuit)


def test_qft_routing_preserves_the_unitary():
    coupling_map = CouplingMap.from_grid(3, 3)
    qft = QuantumCircuit(9)
    qft.append(QFTGate(9), range(9))
    qft = transpile(qft, basis_gates=["cz", "rz", "sx", "x"], optimization_level=0)
    assert equivalent(route(qft, coupling_map, AddSwap(coupling_map)), qft)


def test_transpile_with_layout_and_routing_plugins():
    # The backend is as wide as the circuit, so the two operators can be compared.
    backend = GenericBackendV2(num_qubits=7, seed=1)
    circuit = random_circuit(7, 8, seed=7)
    circuit.measure_all()
    out = transpile(
        circuit,
        backend,
        layout_method="add_swap",
        routing_method="add_swap",
        seed_transpiler=3,
    )
    unmeasured = out.remove_final_measurements(inplace=False)
    assert equivalent(unmeasured, circuit.remove_final_measurements(inplace=False))


def test_transpile_with_only_a_coupling_map():
    circuit = random_circuit(7, 6, seed=2)
    out = transpile(
        circuit,
        coupling_map=CouplingMap.from_line(7),
        layout_method="add_swap",
        routing_method="add_swap",
        seed_transpiler=0,
    )
    assert equivalent(out, circuit)


def log_infidelity(routed, target):
    """Return the two-qubit gate error of a routed circuit as a log-infidelity.

    Each gate uses the better direction of its pair, and a SWAP counts as three
    gates.
    """
    total = 0.0
    for inst in routed.data:
        if len(inst.qubits) == 2:
            a, b = (routed.find_bit(q).index for q in inst.qubits)
            error = min(target["cx"][(a, b)].error, target["cx"][(b, a)].error)
            total -= (3 if inst.operation.name == "swap" else 1) * math.log1p(-error)
    return total


def test_gate_errors_lower_the_error():
    backend = GenericBackendV2(
        num_qubits=19, coupling_map=CouplingMap.from_heavy_hex(3), seed=5
    )
    target, circuit = (
        backend.target,
        QuantumCircuit(19).compose(random_circuit(15, 10, seed=3), range(15)),
    )
    fewest_swaps = route(circuit, target, AddSwap(target, noise_aware=False))
    aware = route(circuit, target, AddSwap(target))
    assert log_infidelity(aware, target) < log_infidelity(fewest_swaps, target)

    # When VF2PostLayout moves the routing afterwards, the plain fewest-SWAP
    # routing competes too, judged on the qubits it would be moved to.
    def settled(routed):
        return settled_error(target, routed, circuit)

    judged = route(circuit, target, AddSwap(target, vf2_post_layout=True))
    assert settled(judged) <= min(settled(aware), settled(fewest_swaps))


def test_layout_plugin_finds_a_perfect_layout():
    # A GHZ chain fits along a path in the heavy-hex lattice, so it needs no SWAP.
    ghz = QuantumCircuit(20)
    ghz.h(0)
    for q in range(19):
        ghz.cx(q, q + 1)
    out = transpile(
        ghz,
        coupling_map=CouplingMap.from_heavy_hex(5),
        basis_gates=["cx", "u"],
        layout_method="add_swap",
        routing_method="add_swap",
        seed_transpiler=0,
    )
    assert out.count_ops()["cx"] == 19


def test_blocks_of_gates_that_commute_run_in_either_order():
    # Three ZZ rotations, each written as CX, RZ, CX. As blocks they commute, so
    # the two on connected qubits can run first and one SWAP is enough for the
    # third. Gate by gate that freedom is lost, because a CX does not commute
    # with another CX that targets its control.
    circuit, coupling_map = QuantumCircuit(3), CouplingMap.from_line(3)
    for a, b in [(0, 2), (1, 0), (1, 2)]:
        circuit.cx(a, b)
        circuit.rz(0.3, b)
        circuit.cx(a, b)
    swaps = {
        model: route(
            circuit, coupling_map, AddSwap(coupling_map, seed=0, commutation=model)
        ).count_ops()["swap"]
        for model in ("blocks", "gates", None)
    }
    assert swaps["blocks"] == swaps[None] == 1 < swaps["gates"]


def test_a_swap_is_undone_where_that_pays():
    # On a line, (0, 2) takes one SWAP, and the gates after it want the qubits
    # back where they were. Swapping the same edge back makes two SWAPs in all,
    # where going round another way makes three. One attempt, with no cutting.
    coupling_map = CouplingMap.from_line(3)
    circuit = QuantumCircuit(3)
    circuit.cx(0, 2)
    circuit.cx(2, 0)
    for _ in range(2):
        circuit.cx(0, 1)
        circuit.cx(1, 0)
        circuit.cx(1, 2)
        circuit.cx(2, 1)
    routed = route(
        circuit,
        coupling_map,
        AddSwap(coupling_map, trials=1, commutation=False, splits=0),
    )
    assert routed.count_ops()["swap"] == 2


def test_a_shared_qubit_walks_to_its_partners():
    # One qubit meets 39 others in turn, as in Bernstein-Vazirani. Walking it
    # from partner to partner costs about one SWAP per partner. A search that
    # adds up its distances to all of them at once pulls it to their middle
    # instead, which costs far more.
    coupling_map, n = CouplingMap.from_heavy_hex(7), 40
    circuit = QuantumCircuit(n)
    for partner in range(n - 1):
        circuit.cx(partner, n - 1)
    out = transpile(
        circuit,
        coupling_map=coupling_map,
        basis_gates=["cx", "rz", "sx", "x"],
        layout_method="add_swap",
        routing_method="add_swap",
        optimization_level=1,
        seed_transpiler=0,
    )
    assert out.count_ops()["cx"] - (n - 1) < 3.5 * (n - 1)


def test_a_ring_is_laid_out_along_a_path():
    # Heavy-hex has no odd cycles, so a ring of 41 qubits (as in circular
    # ansatz circuits) cannot be embedded. Placing the qubits in the order the
    # gates first meet them lays the ring along a path, which random starting
    # layouts rarely find.
    coupling_map, n = CouplingMap.from_heavy_hex(7), 41
    circuit = QuantumCircuit(n)
    for _ in range(3):
        circuit.cx(n - 1, 0)
        for i in range(n - 1):
            circuit.cx(i, i + 1)
    out = transpile(
        circuit,
        coupling_map=coupling_map,
        basis_gates=["cx", "rz", "sx", "x"],
        layout_method="add_swap",
        routing_method="add_swap",
        optimization_level=1,
        seed_transpiler=0,
    )
    swaps = (out.count_ops()["cx"] - 3 * n) / 3
    assert swaps < 3 * n / 2


def test_routings_are_judged_by_readout_and_idling_too():
    target = GenericBackendV2(
        num_qubits=5, coupling_map=CouplingMap.from_line(5), seed=1
    ).target
    circuit = QuantumCircuit(5, 2)
    circuit.cx(0, 1)
    waiting = circuit.copy()
    for _ in range(20):
        waiting.sx(0)  # qubit 1 idles meanwhile
    measured = circuit.copy()
    measured.measure([0, 1], [0, 1])

    def error(c):
        return settled_error(target, c, c)

    assert error(waiting) > error(circuit) and error(measured) > error(circuit)


def settled_error(target, routed, circuit, merge=False):
    """Return the error the passes would judge this routing of circuit by."""
    return _settled_error(
        target, circuit_to_dag(routed), _carriers(circuit_to_dag(circuit)), merge
    )


def line_with_t2():
    """Build four qubits in a line that differ only in T2.

    The two qubits at one end keep coherence ten times longer.
    """
    target = Target(
        num_qubits=4,
        qubit_properties=[QubitProperties(t2=t2) for t2 in (1e-4, 1e-4, 1e-3, 1e-3)],
    )
    target.add_instruction(
        SXGate(), {(q,): InstructionProperties(duration=1e-6) for q in range(4)}
    )
    target.add_instruction(
        CXGate(),
        {
            edge: InstructionProperties(error=1e-3, duration=1e-6)
            for edge in CouplingMap.from_line(4, bidirectional=True).get_edges()
        },
    )
    return target


def test_idling_costs_the_t2_of_the_qubits_that_idle():
    def error(a, b):
        circuit = waiting_circuit(4, a, b)
        return settled_error(line_with_t2(), circuit, circuit)

    assert error(2, 3) < error(0, 1)


def test_a_routed_circuit_is_moved_to_where_it_idles_least():
    # VF2PostLayout does not count idling. With gate errors the same everywhere,
    # it leaves the circuit on the qubits that lose coherence soonest.
    circuit, placed = (
        waiting_circuit(4, 0, 1),
        AddSwapPostLayout(line_with_t2(), seed=0),
    )
    placed.run(circuit_to_dag(circuit))
    layout = placed.property_set["post_layout"]
    assert {layout[qubit] for qubit in circuit.qubits[:2]} == {2, 3}


def test_the_routing_plugin_moves_the_routed_circuit():
    circuit = QuantumCircuit(3)
    # A triangle, which a line cannot hold without SWAPs.
    for a, b in [(0, 1), (1, 2), (0, 2)] * 3:
        circuit.cx(a, b)
    stages = generate_preset_pass_manager(
        2,
        target=line_with_t2(),
        layout_method="add_swap",
        routing_method="add_swap",
        seed_transpiler=0,
    )
    routed = StagedPassManager(
        ["layout", "routing"], layout=stages.layout, routing=stages.routing
    ).run(circuit)
    assert 0 not in {
        routed.find_bit(qubit).index
        for instruction in routed.data
        for qubit in instruction.qubits
    }


def test_a_barrier_costs_nothing():
    # Qiskit's routing stage puts a barrier across every qubit before the final
    # measurements and takes it out again afterwards.
    circuit = waiting_circuit(4, 2, 3)
    fenced = circuit.copy()
    fenced.barrier()

    def error(c):
        return settled_error(line_with_t2(), c, c)

    assert error(fenced) == error(circuit)


def waiting_circuit(num_qubits, a, b):
    """Build a CX on a and b, then gates on a alone while b waits."""
    circuit = QuantumCircuit(num_qubits)
    circuit.cx(a, b)
    for _ in range(20):
        circuit.sx(a)
    return circuit


@pytest.mark.parametrize("gate", ["cx", "cz"])
def test_a_bridge_keeps_a_good_layout(gate):
    # A gate between the two ends of a line, among gates on both of its edges.
    # A BRIDGE through the middle qubit runs it without moving any qubit.
    coupling_map = CouplingMap.from_line(3)
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cz(1, 2)
    circuit.h(0)
    getattr(circuit, gate)(0, 2)
    circuit.cx(0, 1)
    circuit.cz(1, 2)
    routed = route(
        circuit,
        coupling_map,
        AddSwap(coupling_map, trials=1, commutation=False, splits=0),
    )
    assert "swap" not in routed.count_ops() and routed.count_ops()["cx"] >= 4
    assert equivalent(routed, circuit)


def hidden_swaps_circuit(coupling_map, swaps, gates_per_section, seed):
    """Build a circuit that a known number of SWAPs can route, as in QUBIKOS.

    Each section's gates fit the device under a hidden layout, and one SWAP
    changes that layout between sections. So swaps SWAPs are enough.
    """
    rng = np.random.default_rng(seed)
    edges = list(coupling_map.get_edges())
    n = coupling_map.size()
    where = rng.permutation(n)  # logical qubit on each physical qubit
    circuit = QuantumCircuit(n)
    for section in range(swaps + 1):
        used = [
            edges[i] for i in rng.choice(len(edges), len(edges) // 2, replace=False)
        ]
        for k in rng.integers(len(used), size=gates_per_section):
            p, q = used[k]
            circuit.cz(int(where[p]), int(where[q]))
        if section < swaps:
            p, q = edges[rng.integers(len(edges))]
            where[p], where[q] = where[q], where[p]
    return circuit


def test_a_layout_that_fits_long_stretches_is_found():
    coupling_map = CouplingMap.from_heavy_hex(5)
    circuit = hidden_swaps_circuit(coupling_map, swaps=4, gates_per_section=150, seed=2)
    out = transpile(
        circuit,
        coupling_map=coupling_map,
        basis_gates=["cx", "cz", "swap", "rz", "sx", "x", "h"],
        layout_method="add_swap",
        routing_method="add_swap",
        optimization_level=1,
        seed_transpiler=0,
    )
    ops = out.count_ops()
    # Count the SWAPs, and the BRIDGEs at four CX each.
    assert ops.get("swap", 0) + ops.get("cx", 0) / 4 <= 4


def test_the_anchor_never_costs_error():
    # On a calibrated device the anchored layout is chosen only if it routes
    # with less error than the others, routed the way the routing stage will
    # route it. At level 2 that means the error once Qiskit has merged the
    # gates on each pair.
    coupling_map = CouplingMap.from_heavy_hex(3)
    target = GenericBackendV2(
        num_qubits=coupling_map.size(), coupling_map=coupling_map, seed=2
    ).target
    circuit = hidden_swaps_circuit(coupling_map, swaps=3, gates_per_section=30, seed=2)
    stages = generate_preset_pass_manager(
        2,
        target=target,
        layout_method="add_swap",
        routing_method="add_swap",
        seed_transpiler=0,
    )
    pm = StagedPassManager(
        ["layout", "routing"], layout=stages.layout, routing=stages.routing
    )

    def error():
        return settled_error(target, pm.run(circuit), circuit, merge=True)

    anchored = error()
    with mock.patch("qiskit_add_swap.passes._fitting_layout", return_value=[]):
        assert anchored <= error()


def test_more_layout_searches_never_settle_for_worse():
    # Every search adds layouts to choose from, and the choice is made by what
    # the routing stage's attempts reach from each layout.
    circuit, coupling_map = (
        random_circuit(16, 12, seed=3),
        CouplingMap.from_heavy_hex(5),
    )

    def cheapest(searches):
        layout = AddSwapLayout(coupling_map, seed=0, searches=searches)
        layout.run(circuit_to_dag(circuit))
        return min(
            objective
            for _, _, objective, *_ in layout.property_set["add_swap_judged"][2]
        )

    assert cheapest(3) <= cheapest(1)


def test_the_core_takes_every_search_setting_by_name():
    _core.Config(
        width=1, tolerance=0.0, lookahead_weight=0.0, noise=0.0, swap_back=True
    )
    with pytest.raises(TypeError, match="beam"):
        _core.Config(beam=1)


def test_a_swap_merges_with_the_gate_before_it():
    # On a line 0-1-2, qubits 0 and 1 interact, and then 0 has to meet 2. The
    # SWAP on 0 and 1 forms one block with their gate, which Qiskit's
    # optimisation stage turns into two CX. That makes three CX in all, where
    # the SWAP on 1 and 2 would leave five.
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(0, 2)
    coupling_map = CouplingMap.from_line(3)
    routed = route(circuit, coupling_map, AddSwap(coupling_map, trials=1, merge=True))
    basis = ["cx", "u"]
    merged = PassManager(
        [
            Collect2qBlocks(),
            ConsolidateBlocks(basis_gates=basis),
            UnitarySynthesis(basis),
        ]
    ).run(routed)
    assert routed.data[1].operation.name == "swap" and merged.count_ops()["cx"] == 3


def test_a_gate_counts_as_the_cx_it_takes():
    # A SWAP next to a gate that takes three CX adds nothing once the two are
    # merged, so the router has to know how many CX each gate takes.
    circuit = QuantumCircuit(4)
    circuit.cx(0, 1)
    circuit.rzz(0.3, 1, 2)
    circuit.unitary(random_unitary(4, seed=1), [2, 3])
    dag = circuit_to_dag(circuit)
    units, _ = _units(dag, list(dag.topological_op_nodes()))
    assert [gates for _, _, gates, _ in units] == [1, 2, 3]


def test_judging_counts_a_swap_merged_with_a_gate_as_two_cx():
    target = Target(num_qubits=2)
    target.add_instruction(
        CXGate(), {edge: InstructionProperties(error=1e-3) for edge in [(0, 1), (1, 0)]}
    )
    block = QuantumCircuit(2)
    block.cx(0, 1)
    block.swap(0, 1)

    def error(merge):
        return _settled_error(target, circuit_to_dag(block), carriers=2, merge=merge)

    assert math.isclose(error(True) / error(False), 2 / 4)
