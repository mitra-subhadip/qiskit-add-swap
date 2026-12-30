from __future__ import annotations

import copy
import functools
import heapq
import math
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, pairwise

import numpy as np
import rustworkx as rx
from qiskit._accelerate.commutation_analysis import analyze_commutations
from qiskit.circuit import ControlFlowOp, Gate, Qubit
from qiskit.circuit.commutation_library import SessionCommutationChecker
from qiskit.circuit.library import CXGate, CZGate, HGate, SwapGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.quantum_info import Operator
from qiskit.synthesis import TwoQubitBasisDecomposer
from qiskit.transpiler import CouplingMap, Layout, Target
from qiskit.transpiler.basepasses import AnalysisPass, TransformationPass
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import (
    ApplyLayout,
    BarrierBeforeFinalMeasurements,
    VF2Layout,
    VF2PostLayout,
)
from qiskit.transpiler.preset_passmanagers.common import get_vf2_limits

from . import _core

_DECOMPOSER = TwoQubitBasisDecomposer(CXGate())


def _device(coupling_map: CouplingMap | Target, noise_aware: bool) -> _core.Device:
    """Build the core's Device from a CouplingMap or a Target.

    With noise_aware and a Target that reports errors, each edge is priced by its best
    two-qubit gate error. Otherwise every edge costs the same.
    """
    if isinstance(coupling_map, Target):
        target, coupling_map = coupling_map, coupling_map.build_coupling_map()
        if coupling_map is None:
            raise TranspilerError(
                "The target has no connectivity constraints to route for."
            )
    else:
        target = None
    price = target is not None and noise_aware
    edges = [
        (p, q, _edge_error(target, p, q) if price else 0.0)
        for p, q in coupling_map.get_edges()
    ]
    return _core.Device(coupling_map.size(), edges)


def _edge_error(target: Target, p: int, q: int) -> float:
    """Return the lowest two-qubit gate error on a pair, or 0 if none is reported.

    Both directions are checked, because a gate can be turned around with single-qubit
    gates.
    """
    return _edge(target, p, q)[0]


def _edge(target: Target, p: int, q: int) -> tuple[float, float]:
    """Return the error and duration of the best two-qubit gate on a pair.

    Anything the Target does not report counts as 0.
    """
    gates = [(0.0, 0.0)]
    for edge in ((p, q), (q, p)):
        try:
            names = target.operation_names_for_qargs(edge)
        except KeyError:
            # Nothing is defined in this direction, as in a Target built from
            # a coupling map.
            continue
        gates += [
            (props.error, props.duration or 0.0)
            for name in names
            if (props := target[name].get(edge)) is not None and props.error is not None
        ]
    return min(gates[1:], default=gates[0])


def _carriers(dag: DAGCircuit) -> int:
    """Count the qubits that carry the circuit's state.

    These are the qubits that some gate other than a SWAP acts on, followed through the
    SWAPs. Routing moves them around but does not add to them, with one exception: a
    BRIDGE borrows its middle qubit, which then counts if it was free before.
    """
    carrying = set()
    for node in dag.topological_op_nodes():
        if node.op.name == "swap":
            if len(carrying.intersection(node.qargs)) == 1:
                carrying.symmetric_difference_update(node.qargs)
        elif node.op.name != "barrier":
            carrying.update(node.qargs)
    return len(carrying)


def _merged_cx(runs: dict, pair: tuple[int, int], swap: bool, gates: int) -> int:
    """Return how many CX a two-qubit gate adds once Qiskit has merged its block.

    Qiskit's optimisation stage merges every run of gates on one pair of qubits into a
    block of at most three CX, so what a gate adds depends on the run it joins. A SWAP
    in a run of one or two CX costs one more CX. In a run of three or more it costs
    nothing. A gate that joins a lone SWAP even takes one CX off.

    Parameters
    ----------
    runs : dict
        The run each qubit was last in, kept as [pair, CX so far, has a SWAP]. Updated
        in place.
    pair : tuple of int
        The two qubits of the gate.
    swap : bool
        Whether the gate is a SWAP.
    gates : int
        How many CX the gate is worth, if it is not a SWAP.

    Returns
    -------
    int
        The CX the gate adds, which can be negative.
    """

    def cost(gates, swapped):
        if not swapped:
            return gates
        return 3 if gates == 0 else gates + (gates < 3)

    run = runs.get(pair[0])
    if (
        run is None
        or run is not runs.get(pair[1])
        or run[0] != pair
        or (swap and run[2])
    ):
        run = runs[pair[0]] = runs[pair[1]] = [pair, 0, False]
    before = cost(*run[1:])
    run[1:] = (run[1], True) if swap else (run[1] + gates, run[2])
    return cost(*run[1:]) - before


def _post_layout(target: Target, routed: DAGCircuit) -> list[int]:
    """Return where VF2PostLayout would move each qubit of a routed DAG.

    VF2PostLayout is run the way Qiskit runs it after routing, with the limits of
    optimisation level 2.
    """
    limits = get_vf2_limits(2, None, None)
    vf2 = VF2PostLayout(
        target,
        seed=-1,
        strict_direction=False,
        call_limit=limits.call_limit,
        max_trials=limits.max_trials,
    )
    vf2.run(routed)
    moved = vf2.property_set["post_layout"]
    return [i if moved is None else moved[bit] for i, bit in enumerate(routed.qubits)]


def _load(
    target: Target, routed: DAGCircuit, index, carriers: int, merge: bool
) -> tuple[dict, dict, float, list]:
    """Summarise what a routed DAG asks of the device when placed on given qubits.

    Parameters
    ----------
    target : Target
        The device.
    routed : DAGCircuit
        The routed circuit.
    index : list of int
        The device qubit under each qubit of the DAG.
    carriers : int
        How many qubits carry the circuit's state (see _carriers).
    merge : bool
        Count a SWAP as what it adds to the block it merges into, not as three CX.

    Returns
    -------
    cx : dict
        The number of CX on each pair of qubits.
    readouts : dict
        The number of readouts of each qubit.
    idle : float
        The total idle time. This is the length of an as-soon-as-possible schedule times
        carriers, less the time spent in gates.
    used : list of int
        The qubits the circuit uses.
    """
    edge = functools.cache(lambda p, q: _edge(target, p, q))
    names = target.operation_names
    one = functools.cache(
        lambda name, *qubits: target[name].get(qubits) if name in names else None
    )
    position = {bit: i for i, bit in enumerate(routed.qubits)}
    cx, readouts, free, working, runs = {}, {}, {}, 0.0, {}
    # op_nodes() gives the operations in the order they were added, which is a
    # topological order.
    for node in routed.op_nodes():
        name = node.op.name
        if name == "barrier":
            # A barrier takes no time, and Qiskit removes its own later.
            continue
        qubits = [position[bit] for bit in node.qargs]
        if len(qubits) == 2:
            pair = tuple(sorted(qubits))
            swap = name == "swap"
            gates = 0 if swap else _cx(node.op)
            times = (
                _merged_cx(runs, pair, swap, gates) if merge else 3 if swap else gates
            )
            cx[pair] = cx.get(pair, 0) + times
            length = max(times, 0) * edge(*sorted(index[q] for q in pair))[1]
        else:
            props = one(name, *(index[q] for q in qubits))
            length = (props.duration or 0.0) if props is not None else 0.0
            if name == "measure":
                readouts[qubits[0]] = readouts.get(qubits[0], 0) + 1
        start = max((free.get(q, 0.0) for q in qubits), default=0.0)
        for q in qubits:
            free[q] = start + length
        working += length * len(qubits)
    return (
        cx,
        readouts,
        max(0.0, carriers * max(free.values(), default=0.0) - working),
        list(free),
    )


def _prices(target: Target) -> tuple[dict, list, list]:
    """Return what the device charges for gates, readouts and waiting.

    Returns
    -------
    gate : dict
        The log-infidelity of a CX on each connected pair.
    readout : list of float
        The log-infidelity of each qubit's readout, 0 where no error is reported.
    t2 : list
        Each qubit's T2, None where it is not reported.
    """

    def log_error(error):
        return -math.log1p(-min(error or 0.0, 1 - 1e-9))

    edges = {tuple(sorted(edge)) for edge in target.build_coupling_map().get_edges()}
    measure = target["measure"] if "measure" in target.operation_names else {}
    properties = target.qubit_properties or [None] * target.num_qubits
    return (
        {edge: log_error(_edge_error(target, *edge)) for edge in edges},
        [
            log_error(getattr(measure.get((q,)), "error", None))
            for q in range(target.num_qubits)
        ],
        [getattr(qubit, "t2", None) for qubit in properties],
    )


def _error(prices: tuple, load: tuple, index) -> float:
    """Estimate the log-infidelity of a routed DAG placed on index.

    Takes the device's prices (from _prices) and the DAG's load (from _load) and adds up
    two-qubit gates, readouts, and idling at the mean T2 of the qubits used.
    """
    (gate, readout, t2), (cx, readouts, idle, used) = prices, load
    total = sum(
        times * gate[tuple(sorted((index[a], index[b])))]
        for (a, b), times in cx.items()
    )
    total += sum(times * readout[index[q]] for q, times in readouts.items())
    coherence = [t for q in used if (t := t2[index[q]])]
    return total + (idle * len(coherence) / sum(coherence) if coherence else 0.0)


def _settled_error(
    target: Target, routed: DAGCircuit, carriers: int, merge: bool = False, prices=None
) -> float:
    """Estimate a routed DAG's log-infidelity after VF2PostLayout has moved it.

    This is the error on the qubits VF2PostLayout would pick, which is what counts when
    that pass runs next. Pass prices to avoid working them out again.
    """
    index = _post_layout(target, routed)
    return _error(
        prices or _prices(target), _load(target, routed, index, carriers, merge), index
    )


def _embeddings(
    coupling_map: CouplingMap,
    qubits: list[int],
    pairs,
    seed,
    restarts: int = 40,
    each: int = 400,
    call_limit: int = 100_000,
):
    """Yield places on the device where the circuit fits without SWAPs.

    VF2 lists embeddings one neighbourhood at a time, so left alone it never gets far
    from where it starts. To reach the rest of the device we start it again from random
    orderings of the device's qubits.

    Parameters
    ----------
    coupling_map : CouplingMap
        The device.
    qubits : list of int
        The qubits to place.
    pairs : iterable of tuple
        The pairs of qubits that must land on connected device qubits.
    seed : int or None
        Seed for the random orderings.
    restarts : int
        How many random orderings to start from.
    each : int
        How many embeddings to take from each ordering.
    call_limit : int
        VF2's call limit for each ordering.

    Yields
    ------
    dict
        A device qubit for each of qubits.
    """
    node = {q: i for i, q in enumerate(qubits)}
    pattern = rx.PyGraph()
    pattern.add_nodes_from(qubits)
    pattern.add_edges_from_no_data([(node[a], node[b]) for a, b in pairs])
    links = {tuple(sorted(edge)) for edge in coupling_map.get_edges()}
    rng = np.random.default_rng(seed)
    for _ in range(restarts):
        order = rng.permutation(coupling_map.size()).tolist()
        at = {p: i for i, p in enumerate(order)}
        device = rx.PyGraph()
        device.add_nodes_from(order)
        device.add_edges_from_no_data([(at[p], at[q]) for p, q in links])
        found = rx.vf2_mapping(
            device,
            pattern,
            subgraph=True,
            induced=False,
            id_order=False,
            call_limit=call_limit,
        )
        for mapping in islice(found, each):
            yield {qubits[q]: order[p] for p, q in mapping.items()}


def _analysis(
    dag: DAGCircuit, models: list
) -> tuple[list[DAGOpNode], list, list, list]:
    """Break a DAG down into what the router needs.

    Parameters
    ----------
    dag : DAGCircuit
        The circuit.
    models : list
        The dependency models to analyse it under (see _dependencies).

    Returns
    -------
    nodes : list of DAGOpNode
        The operations in topological order.
    units : list of tuple
        The routing units.
    op_unit : list
        The unit of each operation, or None.
    orders : list
        One dependency list per model. Models that give the same dependencies are listed
        once.
    """
    nodes = list(dag.topological_op_nodes())
    units, op_unit = _units(dag, nodes)
    orders = []
    for model in models:
        if (order := _dependencies(dag, nodes, op_unit, model)) not in orders:
            orders.append(order)
    return nodes, units, op_unit, orders


def _moved(
    analysis: tuple, dag: DAGCircuit, moved: DAGCircuit, layout: list[int]
) -> tuple:
    """Translate the analysis of a DAG to the same circuit under a layout.

    Every qubit still sees the same operations in the same order, so the units and
    dependencies are the same. Only the numbering differs, and renumbering is much
    cheaper than analysing the circuit again for every layout we want to try.

    Parameters
    ----------
    analysis : tuple
        What _analysis returned for dag.
    dag : DAGCircuit
        The original circuit.
    moved : DAGCircuit
        The same circuit with qubit i placed on qubit layout[i].
    layout : list of int
        The placement.

    Returns
    -------
    tuple
        The analysis of moved, in the same form.
    """
    nodes, units, op_unit, orders = analysis
    moved_nodes = list(moved.topological_op_nodes())
    here = {node._node_id: i for i, node in enumerate(nodes)}
    there = {node._node_id: i for i, node in enumerate(moved_nodes)}
    to = [0] * len(nodes)
    for bit, p in zip(dag.qubits, layout, strict=True):
        wires = (
            dag.nodes_on_wire(bit, only_ops=True),
            moved.nodes_on_wire(moved.qubits[p], only_ops=True),
        )
        for node, other in zip(*wires, strict=True):
            to[here[node._node_id]] = there[other._node_id]
    back = sorted(range(len(nodes)), key=to.__getitem__)
    # Units are numbered in the order their first gates appear.
    number: dict[int, int] = {}
    for i in back:
        if op_unit[i] is not None:
            number.setdefault(op_unit[i], len(number))
    moved_units = [None] * len(units)
    for unit, (a, b, *rest) in enumerate(units):
        moved_units[number[unit]] = (layout[a], layout[b], *rest)
    moved_op_unit = [None if op_unit[i] is None else number[op_unit[i]] for i in back]
    return (
        moved_nodes,
        moved_units,
        moved_op_unit,
        [[sorted(to[j] for j in order[i]) for i in back] for order in orders],
    )


def _problems(
    analysis: tuple, qubits: int
) -> tuple[list[DAGOpNode], list[_core.Circuit]]:
    """Return the operations and one core Circuit per dependency model."""
    nodes, units, op_unit, orders = analysis
    return nodes, [_core.Circuit(qubits, units, order, op_unit) for order in orders]


def _circuits(
    dag: DAGCircuit, models: list
) -> tuple[list[DAGOpNode], list[_core.Circuit]]:
    """Analyse a DAG into its operations and one core Circuit per model."""
    return _problems(_analysis(dag, models), len(dag.qubits))


def _units(
    dag: DAGCircuit, nodes: list[DAGOpNode]
) -> tuple[list[tuple[int, int, int, bool]], list[int | None]]:
    """Group the two-qubit gates into routing units.

    A unit is a run of two-qubit gates on the same pair, with nothing but single-qubit
    gates on those two qubits in between. The router moves it as one piece. A unit that
    is a single CX or CZ can also run as a BRIDGE.
    """
    qubit = {bit: i for i, bit in enumerate(dag.qubits)}
    units: list[list[int]] = []
    op_unit: list[int | None] = [None] * len(nodes)
    last: dict[int, int] = {}  # qubit -> unit it can still extend
    loose: dict[int, list[int]] = {}  # qubit -> single-qubit gates since that unit
    for i, node in enumerate(nodes):
        if isinstance(node.op, ControlFlowOp):
            raise TranspilerError("AddSwap does not route control flow.")
        qubits = [qubit[bit] for bit in node.qargs]
        gate = isinstance(node.op, Gate) and not node.cargs
        if gate and len(qubits) > 2:
            raise TranspilerError(
                f"Cannot route the {len(qubits)}-qubit gate '{node.op.name}'."
            )
        if gate and len(qubits) == 1:
            loose.setdefault(qubits[0], []).append(i)
            continue
        if gate and len(qubits) == 2:
            a, b = qubits
            unit = last.get(a)
            if unit is not None and last.get(b) == unit:
                for j in loose.get(a, []) + loose.get(b, []):
                    op_unit[j] = unit
                units[unit][2] += _cx(node.op)
                units[unit][3] = False
            else:
                unit = len(units)
                units.append([a, b, _cx(node.op), _bridgeable(node.op)])
                last[a] = last[b] = unit
            op_unit[i] = unit
            loose[a], loose[b] = [], []
            continue
        # Anything else (a measurement, say) ends the units on its qubits.
        for q in qubits:
            last.pop(q, None)
            loose.pop(q, None)
    return [tuple(u) for u in units], op_unit


@functools.lru_cache(maxsize=1 << 16)
def _cx_of(matrix: bytes) -> int:
    """Return how many CX the gate with this matrix needs, at least one."""
    return max(
        1,
        _DECOMPOSER.num_basis_gates(np.frombuffer(matrix, dtype=complex).reshape(4, 4)),
    )


def _cx(op) -> int:
    """Return how many CX a two-qubit gate takes once compiled.

    A gate without a fixed matrix, such as one with an unbound parameter, counts as one.
    """
    if isinstance(op, (CXGate, CZGate)):
        return 1
    try:
        return _cx_of(Operator(op).data.astype(complex).tobytes())
    except Exception:  # The gate has no fixed matrix.
        return 1


def _bridgeable(op) -> bool:
    return isinstance(op, (CXGate, CZGate)) and op.ctrl_state == 1 and not op.params


def _bridge(out: DAGCircuit, op, a, m, c) -> None:
    """Append op, a CX or CZ on a and c, as a BRIDGE through m.

    A BRIDGE is four CX. For a CZ, Hadamards on c turn it into a CX and back.
    """
    if isinstance(op, CZGate):
        out.apply_operation_back(HGate(), (c,), (), check=False)
    for x, y in ((a, m), (m, c), (a, m), (m, c)):
        out.apply_operation_back(CXGate(), (x, y), (), check=False)
    if isinstance(op, CZGate):
        out.apply_operation_back(HGate(), (c,), (), check=False)


def _dependencies(
    dag: DAGCircuit, nodes: list[DAGOpNode], op_unit: list[int | None], model
) -> list[list[int]]:
    """List, for each operation, the earlier operations it must come after.

    On each qubit the operations are split into consecutive groups whose members commute
    with one another. An operation has to follow everything in the group before its own.
    The model decides how the groups are formed.

    * "gates" uses Qiskit's commutation analysis, one gate at a time.
    * "blocks" takes each unit as a whole (see _commuting_blocks).
    * Anything else puts every operation in a group of its own, which keeps the written
      order.

    Operations on classical bits always keep their order.
    """
    index = {node._node_id: i for i, node in enumerate(nodes)}
    preds: list[set[int]] = [set() for _ in nodes]

    def wire(bit):
        return [index[node._node_id] for node in dag.nodes_on_wire(bit, only_ops=True)]

    if model == "gates":
        sets = analyze_commutations(dag, SessionCommutationChecker.cc)

        def groups(bit):
            return [
                [(index[n._node_id],) * 2 for n in group if isinstance(n, DAGOpNode)]
                for group in sets[bit]
            ][1:-1]

    elif model == "blocks":
        commute = _commuting_blocks(nodes, op_unit)

        def groups(bit):
            # One entry per unit (all its operations on this qubit) and one per
            # operation outside units, each as [first, last].
            runs = []
            for i in wire(bit):
                if (
                    runs
                    and op_unit[i] is not None
                    and op_unit[i] == op_unit[runs[-1][1]]
                ):
                    preds[i].add(runs[-1][1])
                    runs[-1][1] = i
                else:
                    runs.append([i, i])
            found = []
            for run in runs:
                if found and all(commute(other[0], run[0]) for other in found[-1]):
                    found[-1].append(run)
                else:
                    found.append([run])
            return found
    else:

        def groups(bit):
            return [[(i, i)] for i in wire(bit)]

    for bit in dag.qubits:
        found = groups(bit)
        for before, after in pairwise(found):
            for first, _ in after:
                preds[first].update(last for _, last in before)
    for bit in dag.clbits:
        for before, after in pairwise(wire(bit)):
            preds[after].add(before)
    return [sorted(p) for p in preds]


def _commuting_blocks(nodes: list[DAGOpNode], op_unit: list[int | None]):
    """Return a test for whether two operations commute as parts of their units.

    Each operation is taken together with the rest of its unit, and two such blocks
    commute if their matrices do. This finds freedom that looking at one gate at a time
    misses. The ZZ rotations of a QAOA or Trotter layer commute, and so do the
    controlled phases of a QFT, even though the CX and RZ gates they are written with do
    not.
    """
    members: dict = {}
    for i, unit in enumerate(op_unit):
        members.setdefault(i if unit is None else -1 - unit, []).append(i)

    def block_of(i):
        return i if op_unit[i] is None else -1 - op_unit[i]

    @functools.cache
    def block(key):
        """Return the block's qubits, its matrix and whether the matrix is diagonal.

        The matrix is None if some operation in the block has no fixed matrix.
        """
        ops = [nodes[i] for i in members[key]]
        qubits = list(dict.fromkeys(bit for node in ops for bit in node.qargs))
        if any(
            not isinstance(node.op, Gate) or node.cargs or node.op.is_parameterized()
            for node in ops
        ):
            return qubits, None, False
        matrix = Operator(np.eye(2 ** len(qubits)))
        for node in ops:
            matrix = matrix.compose(
                Operator(node.op), qargs=[qubits.index(bit) for bit in node.qargs]
            )
        return (
            qubits,
            matrix,
            bool(np.allclose(matrix.data, np.diag(np.diagonal(matrix.data)))),
        )

    @functools.cache
    def commuting(matrix_a, on_a, matrix_b, on_b):
        """Return whether two matrices commute, given the qubits each acts on.

        The matrices are passed as bytes so that the answer can be cached.
        """
        qubits = len({*on_a, *on_b})

        def wide(matrix, on):
            small = np.frombuffer(matrix, dtype=complex).reshape(2 ** len(on), -1)
            return Operator(np.eye(2**qubits)).compose(Operator(small), qargs=on)

        a, b = wide(matrix_a, on_a), wide(matrix_b, on_b)
        return a.compose(b) == b.compose(a)

    @functools.cache
    def commute(a, b):
        (qubits_a, matrix_a, diagonal_a), (qubits_b, matrix_b, diagonal_b) = (
            block(a),
            block(b),
        )
        if matrix_a is None or matrix_b is None or (diagonal_a and diagonal_b):
            return matrix_a is not None and matrix_b is not None
        qubits = list(dict.fromkeys(qubits_a + qubits_b))

        def on(own):
            return tuple(qubits.index(bit) for bit in own)

        # Passing matrices and relative positions, not the blocks themselves,
        # lets the cache answer once for all blocks that look alike.
        return commuting(
            matrix_a.data.tobytes(), on(qubits_a), matrix_b.data.tobytes(), on(qubits_b)
        )

    return lambda i, j: commute(block_of(i), block_of(j))


def _models(commutation) -> list:
    """Expand the commutation setting into the dependency models to route under."""
    return {
        None: ["blocks", "gates", None],
        True: ["blocks", "gates"],
        False: [None],
    }.get(commutation, [commutation])


def _rebuild(
    dag: DAGCircuit, nodes: list[DAGOpNode], steps, layout: list[int]
) -> DAGCircuit:
    """Build the routed DAG from the router's steps, starting from layout."""
    out = dag.copy_empty_like()
    qubits, swap = out.qubits, SwapGate()
    physical = list(layout)
    owner = {p: logical for logical, p in enumerate(physical)}
    wire = {bit: i for i, bit in enumerate(dag.qubits)}
    for kind, a, b in steps:
        if kind != "swap":
            node = nodes[a]
            qargs = tuple(qubits[physical[wire[bit]]] for bit in node.qargs)
            if kind == "bridge" and len(qargs) == 2:
                _bridge(out, node.op, qargs[0], qubits[b], qargs[1])
            else:
                out.apply_operation_back(node.op, qargs, node.cargs, check=False)
            continue
        out.apply_operation_back(swap, (qubits[a], qubits[b]), (), check=False)
        x, y = owner.pop(a, None), owner.pop(b, None)
        if x is not None:
            physical[x], owner[b] = b, x
        if y is not None:
            physical[y], owner[a] = a, y
    return out


def _together(calls) -> list:
    """Run several calls at the same time and return their results in order.

    Each call is (function, *arguments). The Rust core releases the GIL, so the threads
    really do run in parallel.
    """
    with ThreadPoolExecutor() as pool:
        return list(pool.map(lambda call: call[0](*call[1:]), calls))


def _halved(*arguments) -> list:
    """Route by halves and return a list like the attempts, empty if not cut."""
    halves = _core.halved(*arguments)
    return [halves] if halves else []


def _routings(
    dag: DAGCircuit,
    problems,
    devices,
    config: _core.Config,
    whole=True,
    halves=False,
    swap_back: _core.Config | None = None,
    models=None,
) -> tuple[list, list, list]:
    """Run the routings the routing stage makes, all at the same time.

    Parameters
    ----------
    dag : DAGCircuit
        The circuit, already laid out on the device.
    problems : list
        The core Circuit for each dependency model.
    devices : list
        The core Devices to route on. The first is the real one.
    config : Config
        The core settings.
    whole : bool
        Make every attempt on the first device, plus the attempts each further device
        adds that the first did not make.
    halves : bool
        Route by halves on the first device.
    swap_back : Config, optional
        Make the attempts again under this config.
    models : iterable of int, optional
        Limit the work to these dependency models.

    Returns
    -------
    whole, halves, back : list
        The routings of each kind. Every routing carries the index of its dependency
        model at the end.
    """
    start, fresh = list(range(len(dag.qubits))), _core.fresh_on_uniform(config)
    models = range(len(problems)) if models is None else models

    def attempts(config):
        return [
            (
                m,
                _core.attempts,
                device,
                problems[m],
                start,
                config,
                fresh if i else None,
            )
            for i, device in enumerate(devices)
            for m in models
        ]

    calls = [
        attempts(config) if whole else [],
        [
            (m, _halved, devices[0], problems[m], start, config)
            for m in models
            if halves
        ],
        attempts(swap_back) if swap_back else [],
    ]
    found = iter(_together([call[1:] for group in calls for call in group]))
    return tuple(
        [
            (*routing, m)
            for (m, *_), routings in zip(group, found, strict=False)
            for routing in routings
        ]
        for group in calls
    )


def _pays(other, best) -> bool:
    """Return whether one routing should replace the best so far.

    It should if it is clearly cheaper (by TOLERANCE), or cheaper and no deeper.

    Parameters
    ----------
    other, best : tuple
        Two routings, with the objective at index 2 and the depth at index 3.
    """
    return other[2] < (1 - TOLERANCE) * best[2] or (
        other[2] < best[2] and other[3] <= best[3]
    )


def _rank(target: Target | None):
    """Return the key that routings are compared by.

    Routings on a calibrated device have been judged, so they compare by error and then
    objective. The others compare by objective and then depth.
    """
    return (
        (lambda routing: routing[2:4])
        if target is None
        else (lambda routing: routing[:2])
    )


def _judged(target: Target, dag: DAGCircuit, nodes, routings, merge: bool) -> list:
    """Put each routing's error after VF2PostLayout at the front of its tuple."""
    start, carriers, prices = (
        list(range(len(dag.qubits))),
        _carriers(dag),
        _prices(target),
    )
    return [
        (
            _settled_error(
                target, _rebuild(dag, nodes, steps, start), carriers, merge, prices
            ),
            objective,
            steps,
            final,
            *rest,
        )
        for steps, final, objective, *rest in routings
    ]


def _shape(dag: DAGCircuit, nodes) -> list:
    """Describe the circuit a routing was made for: each operation's name and bits.

    AddSwap compares this to check that routings handed over by AddSwapLayout belong to
    the circuit it has been given.
    """

    def index(bits):
        return tuple(dag.find_bit(bit).index for bit in bits)

    return [(node.op.name, index(node.qargs), index(node.cargs)) for node in nodes]


class AddSwap(TransformationPass):
    """Route a circuit with a commutation-aware beam search.

    The DAG must already be laid out on the device's physical qubits. Sets final_layout,
    as Qiskit's routing passes do.

    Parameters
    ----------
    coupling_map : CouplingMap or Target
        The device. With a Target, its two-qubit gate errors steer the routing.
    seed : int, optional
        Seed for the randomised attempts.
    trials : int, optional
        Number of routing attempts. The first ones are deterministic and the rest add
        noise to the search. All of them are made a second time with swapping back
        allowed (undoing a SWAP once gates have run since), and that result is kept
        where it pays.
    depth_weight : float, optional
        How many SWAPs one layer of two-qubit depth is worth. The default, 0, minimises
        SWAPs only. A value such as 0.05 prefers SWAPs that can run in parallel.
    commutation : {"gates", "blocks"} or bool, optional
        Which gates the router may reorder. "gates" lets gates that commute run in
        either order. "blocks" does the same for whole runs of gates on one pair of
        qubits, which can commute even when their gates do not (two ZZ rotations written
        as CX and RZ, for example). False keeps the written order. True routes under
        both kinds of commutation and None (the default) under all three, keeping the
        best result. More freedom usually wins, but structured circuits such as the QFT
        can do better with less.
    noise_aware : bool, default=True
        Price SWAPs and gates by the Target's gate errors.
    splits : int, optional
        How many times to cut the circuit in half, recursively, and route the halves
        separately. A cut is kept only where it clearly beats routing in one piece (by
        5%), or beats it without adding depth. 0 never cuts. When routings are judged
        after VF2PostLayout, only the dependency model whose whole routing came out best
        is cut.
    vf2_post_layout : bool, default=False
        Set this when VF2PostLayout runs after this pass, as it does in Qiskit's preset
        pass managers. With noise_aware, every attempt is then judged by its error after
        VF2PostLayout has moved it, and plain fewest-SWAP routings compete too. On good
        qubits a compact routing often beats one that detours around bad edges.
    merge : bool, default=False
        Set this when a later pass merges the gates on each pair of qubits into blocks
        of at most three CX, as Qiskit's optimisation stage does from level 2. A SWAP
        next to a gate on the same two qubits then adds one CX or none, not three, and
        the search places SWAPs where they merge.
    """

    def __init__(
        self,
        coupling_map,
        seed=None,
        trials=None,
        depth_weight=None,
        commutation=None,
        noise_aware=True,
        splits=None,
        vf2_post_layout=False,
        merge=False,
    ):
        super().__init__()
        self.devices, self.target = _devices(coupling_map, noise_aware, vf2_post_layout)
        settings = {
            "trials": trials,
            "seed": seed,
            "depth_weight": depth_weight,
            "merge": merge,
        }
        self.config = _core.Config(splits=splits, **settings)
        self.swap_back = _core.Config(swap_back=True, **settings)
        self.commutation, self.merge = commutation, merge

    def run(self, dag):
        """Route the DAG and return the routed DAG."""
        device = self.devices[0]
        if len(dag.qubits) != device.num_qubits:
            raise TranspilerError(
                f"The DAG has {len(dag.qubits)} qubits and the device"
                f" {device.num_qubits}; run a layout pass and ApplyLayout first."
            )
        nodes, problems = _circuits(dag, _models(self.commutation))
        # AddSwapLayout may already have made and judged these attempts for this
        # very circuit.
        target, shape, whole = self.property_set["add_swap_judged"] or (
            None,
            None,
            None,
        )
        if target is not self.target or shape != _shape(dag, nodes):
            whole = _routings(dag, problems, self.devices, self.config)[0]
            if self.target is not None:
                whole = _judged(self.target, dag, nodes, whole, self.merge)
        if self.target is None:
            # The same rule as route() in the core. The routings by halves, and
            # then those that swap back, replace the best so far only if they
            # clearly pay, or pay without adding depth.
            _, *others = _routings(
                dag,
                problems,
                self.devices,
                self.config,
                whole=False,
                halves=True,
                swap_back=self.swap_back,
            )
            best = min(whole, key=_rank(None))
            for other in (
                min(routings, key=_rank(None)) for routings in others if routings
            ):
                best = other if _pays(other, best) else best
            steps, final, *_ = best
        else:
            # Halves are tried only in the dependency model whose whole routing
            # came out best.
            judged = whole
            *_, model = min(judged, key=_rank(self.target))
            _, halves, back = _routings(
                dag,
                problems,
                self.devices,
                self.config,
                whole=False,
                halves=True,
                swap_back=self.swap_back,
                models=[model],
            )
            judged = judged + _judged(
                self.target, dag, nodes, halves + back, self.merge
            )
            _, _, steps, final, *_ = min(judged, key=_rank(self.target))
        routed = _rebuild(dag, nodes, steps, list(range(len(dag.qubits))))
        layout = Layout(dict(zip(dag.qubits, final, strict=True)))
        previous = self.property_set["final_layout"]
        self.property_set["final_layout"] = (
            layout if previous is None else previous.compose(layout, dag.qubits)
        )
        return routed


# The label of the barrier Qiskit puts before the final measurements.
_PROTECTION = "qiskit.transpiler.internal.routing.protection.barrier"

# How much cheaper a routing by halves, or one that swaps back, has to be before
# it is kept whatever its depth. Matches MARGIN in the core.
TOLERANCE = 0.05

# How many layout searches AddSwapLayout runs by default. More searches find
# better layouts. On our benchmarks five need 4% fewer SWAPs than one and take
# about three times as long.
SEARCHES = 1


def _fitting_layout(
    dag: DAGCircuit,
    coupling_map: CouplingMap,
    call_limit: int = 100_000,
    rounds: int = 16,
) -> list[int | None]:
    """Find a placement under which long stretches of the circuit need no SWAP.

    VF2Layout can only say whether a whole set of gates fits the device. We use that to
    build something more useful. First take the longest prefix of the two-qubit gates
    that fits. The first gate that does not fit tells us that one of its two qubits has
    moved by then, so both are set aside, and the longest following run of gates on the
    other qubits is added, and so on. The later gates are worth having because they pin
    down where the qubits that never move should go.

    Each run is found by bisection. A VF2 search that runs out of calls counts as not
    fitting, which can only make a run shorter.

    Parameters
    ----------
    dag : DAGCircuit
        The circuit.
    coupling_map : CouplingMap
        The device.
    call_limit : int
        VF2's call limit for each fit.
    rounds : int
        The most runs to add.

    Returns
    -------
    list
        A physical qubit for each qubit, or None for a qubit that no accepted gate
        touches.
    """
    index = {bit: i for i, bit in enumerate(dag.qubits)}
    pairs = [tuple(index[b] for b in node.qargs) for node in dag.two_qubit_ops()]

    def fit(gates) -> list[int | None] | None:
        graph = DAGCircuit()
        graph.add_qubits(dag.qubits)
        for a, b in gates:
            graph.apply_operation_back(
                CZGate(), (dag.qubits[a], dag.qubits[b]), (), check=False
            )
        vf2 = VF2Layout(
            coupling_map=coupling_map,
            seed=-1,
            call_limit=call_limit,
            strict_direction=False,
        )
        vf2.run(graph)
        layout = vf2.property_set["layout"]
        touched = {q for pair in gates for q in pair}
        return (
            None
            if layout is None
            else [
                layout[bit] if i in touched else None
                for i, bit in enumerate(dag.qubits)
            ]
        )

    def longest(accepted, candidates):
        """Return how many leading candidates fit along with accepted, and where."""
        found, low, high = (0, None), 1, len(candidates)
        while low <= high:
            middle = (low + high) // 2
            if (layout := fit(accepted + candidates[:middle])) is not None:
                found, low = (middle, layout), middle + 1
            else:
                high = middle - 1
        return found

    accepted, rest, moved, anchor = [], pairs, set(), []
    for _ in range(rounds):
        candidates = [
            pair for pair in rest if pair[0] not in moved and pair[1] not in moved
        ]
        if not candidates:
            break
        taken, layout = longest(accepted, candidates)
        if taken:
            accepted, anchor = accepted + candidates[:taken], layout
        if taken == len(candidates):
            break
        # The first gate that does not fit shows which qubits have moved.
        moved.update(candidates[taken])
        rest = candidates[taken + 1 :]
    return anchor


def _devices(
    coupling_map, noise_aware: bool, vf2_post_layout: bool
) -> tuple[list[_core.Device], Target | None]:
    """Return the devices to route on and the Target to judge routings by.

    Returns
    -------
    devices : list
        The core Devices. When routings are judged after VF2PostLayout on a calibrated
        device, an error-free copy is added so that fewest-SWAP routings compete.
    target : Target or None
        The Target to judge by, or None to judge by the router's own objective.
    """
    devices = [_device(coupling_map, noise_aware)]
    if not vf2_post_layout or devices[0].uniform:
        return devices, None
    return [*devices, _device(coupling_map, False)], coupling_map


class AddSwapLayout(AnalysisPass):
    """Choose a layout by trying layouts out with the router.

    Sets layout, for ApplyLayout.

    A search starts from random layouts (the first search from the trivial layout too)
    and from two greedy placements. One of the placements is built around a layout under
    which long stretches of the circuit need no SWAP, found with VF2. Every start is
    refined with quick forward and backward routing passes. The most promising of them
    and the placements are then routed with the full search. This is done under each
    dependency model, and on a noisy Target with vf2_post_layout once more counting
    SWAPs only.

    One routing is a poor guide to what the routing stage will reach from a layout. So
    every layout the searches settle on is routed with all of AddSwap's whole-circuit
    attempts, and the layout with the best routing is chosen: the cheapest, or on a
    noisy Target with vf2_post_layout the one with the least error after VF2PostLayout.
    Those routings are handed on to AddSwap, which then only has to add its halves.

    Parameters
    ----------
    coupling_map : CouplingMap or Target
        The device.
    seed : int, optional
        Seed for the random starting layouts.
    trials : int, default=20
        Random starting layouts per search.
    max_iterations : int, default=6
        Forward and backward passes per starting layout.
    finalists : int, default=2
        Refined layouts each search routes with the full search.
    depth_weight : float, optional
        As for AddSwap.
    commutation : {"gates", "blocks"} or bool, optional
        As for AddSwap.
    noise_aware : bool, default=True
        As for AddSwap.
    splits : int, optional
        Accepted to match AddSwap. Not used here, since layouts are judged by
        whole-circuit routings.
    vf2_post_layout : bool, default=False
        As for AddSwap.
    merge : bool, default=False
        As for AddSwap.
    searches : int, default=1
        Number of independent searches, each from different random layouts. More
        searches find better layouts and take longer.
    """

    def __init__(
        self,
        coupling_map,
        seed=None,
        trials=20,
        max_iterations=6,
        finalists=2,
        depth_weight=None,
        commutation=None,
        noise_aware=True,
        splits=None,
        vf2_post_layout=False,
        merge=False,
        searches=SEARCHES,
    ):
        super().__init__()
        self.devices, self.target = _devices(coupling_map, noise_aware, vf2_post_layout)
        self.coupling_map = (
            coupling_map.build_coupling_map()
            if isinstance(coupling_map, Target)
            else coupling_map
        )
        self.config = _core.Config(
            layout_iterations=max_iterations,
            layout_finalists=finalists,
            depth_weight=depth_weight,
            merge=merge,
        )
        # The settings of the routing stage's whole-circuit attempts, which are
        # what the layouts are judged by.
        self.whole = _core.Config(
            seed=seed, depth_weight=depth_weight, splits=0, merge=merge
        )
        self.seed, self.trials, self.commutation, self.merge, self.searches = (
            seed,
            trials,
            commutation,
            merge,
            searches,
        )

    def run(self, dag):
        """Find the layout and store it in the property set."""
        virtual, physical = len(dag.qubits), self.devices[0].num_qubits
        if virtual > physical:
            raise TranspilerError(
                f"{virtual} qubits do not fit on a {physical}-qubit device."
            )
        rng = np.random.default_rng(self.seed)
        anchor = _fitting_layout(dag, self.coupling_map)
        nodes, problems = _circuits(dag, _models(self.commutation))
        searches = [
            [rng.permutation(physical)[:virtual].tolist() for _ in range(self.trials)]
            + [list(range(virtual))] * (search == 0)
            for search in range(self.searches)
        ]
        refined = _together(
            [
                (_core.refine_layout, device, problem, searches, anchor, self.config)
                for device in self.devices
                for problem in problems
            ]
        )
        settled = [
            tuple(layout)
            for search in zip(*refined, strict=True)
            for found in search
            for layout, *_ in filter(None, found)
        ]
        laid = copy.deepcopy(dag)
        laid.add_qubits([Qubit() for _ in range(physical - virtual)])
        # The routing stage will see this circuit with Qiskit's barrier before
        # the final measurements, so it is analysed with the barrier in place.
        barred = BarrierBeforeFinalMeasurements(_PROTECTION).run(copy.deepcopy(laid))
        analysis = _analysis(barred, _models(self.commutation))

        def whole(applied, nodes, problems):
            """Return the whole-circuit routings the routing stage would weigh.

            On a calibrated device each comes with its error in front.
            """
            routings, *_ = _routings(applied, problems, self.devices, self.whole)
            return (
                routings
                if self.target is None
                else _judged(self.target, applied, nodes, routings, self.merge)
            )

        # Route every layout the searches settled on, anchored or not, with all
        # of the routing stage's whole-circuit attempts (the class docstring
        # says why). Each layout is submitted as soon as it has been applied,
        # so routing one overlaps with preparing the next.
        with ThreadPoolExecutor() as pool:
            jobs = {}
            for layout in dict.fromkeys(settled):
                apply = ApplyLayout()
                everywhere = list(layout) + sorted(set(range(physical)) - set(layout))
                apply.property_set["layout"] = Layout(
                    dict(zip(laid.qubits, everywhere, strict=True))
                )
                # ApplyLayout changes the DAG it is given, hence the copy. The
                # barrier goes on afterwards, as in Qiskit's routing stage.
                applied = BarrierBeforeFinalMeasurements(_PROTECTION).run(
                    apply.run(copy.deepcopy(laid))
                )
                nodes, problems = _problems(
                    _moved(analysis, barred, applied, everywhere), physical
                )
                jobs[layout] = (
                    applied,
                    nodes,
                    pool.submit(whole, applied, nodes, problems),
                )
            full = {
                layout: (applied, nodes, done.result())
                for layout, (applied, nodes, done) in jobs.items()
            }
        layout = min(
            full, key=lambda layout: min(map(_rank(self.target), full[layout][2]))
        )
        applied, nodes, routings = full[layout]
        self.property_set["add_swap_judged"] = (
            self.target,
            _shape(applied, nodes),
            routings,
        )
        self.property_set["layout"] = Layout(dict(zip(dag.qubits, layout, strict=True)))


class AddSwapPostLayout(AnalysisPass):
    """Move a routed circuit to the qubits where its estimated error is lowest.

    A drop-in for VF2PostLayout, whose choice it starts from. VF2PostLayout scores the
    embeddings of one neighbourhood by gate and readout errors. This pass also looks at
    embeddings found from random orderings of the device's qubits, and it counts idling
    at the T2 of the qubits used.

    Places are first ranked cheaply, as if the schedule stayed as long as it is now. The
    best few are then scheduled properly to settle it. Sets post_layout, for
    ApplyLayout, unless the circuit is best left where it is.

    Parameters
    ----------
    target : Target
        The device.
    seed : int, optional
        Seed for the random orderings.
    merge : bool, default=False
        As for AddSwap.
    finalists : int, default=8
        How many places get a proper schedule.
    """

    def __init__(self, target, seed=None, merge=False, finalists=8):
        super().__init__()
        self.target, self.seed, self.merge, self.finalists = (
            target,
            seed,
            merge,
            finalists,
        )

    def run(self, dag):
        """Find the best place and store it in the property set."""
        prices, carriers = _prices(self.target), _carriers(dag)

        def load(index):
            return _load(self.target, dag, index, carriers, self.merge)

        start = _post_layout(self.target, dag)
        there = load(start)
        pairs, _, _, used = there

        def everywhere(place) -> list[int]:
            """Extend place to every qubit, putting unused ones on what is left over."""
            spare = iter(sorted(set(range(len(dag.qubits))) - set(place.values())))
            return [
                place[q] if q in place else next(spare) for q in range(len(dag.qubits))
            ]

        places = _embeddings(self.target.build_coupling_map(), used, pairs, self.seed)
        ranked = heapq.nsmallest(
            self.finalists, places, key=lambda place: _error(prices, there, place)
        )
        best = min(
            [start, *map(everywhere, ranked)],
            key=lambda index: _error(prices, load(index), index),
        )
        if best != list(range(len(dag.qubits))):
            layout = Layout(dict(zip(dag.qubits, best, strict=True)))
            for register in dag.qregs.values():
                layout.add_register(register)
            self.property_set["post_layout"] = layout
