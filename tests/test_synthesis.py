"""Check synthesized circuits against the logic they are meant to encode."""

import copy
import itertools
import pickle
import random
import tracemalloc
from dataclasses import dataclass

import numpy as np
import pytest

from p_kit import psl
from p_kit.psl import context
from p_kit.psl.gates import ANDGate, FullAdder, ORGate

GATES = {gate: (gate.J.copy(), gate.h.copy()) for gate in (ANDGate, FullAdder, ORGate)}


@pytest.fixture(autouse=True)
def pristine_gates():
    """Gates share their class arrays, which other tests edit in place."""
    for gate, (J, h) in GATES.items():
        gate.J[...] = J
        gate.h[...] = h


def ground_states(J, h):
    """Return the minimum-energy states of (J, h) as a set of 0/1 tuples."""
    J = np.asarray(J, dtype=float)
    h = np.asarray(h, dtype=float).ravel()
    states = np.array(list(itertools.product([-1, 1], repeat=len(h))))
    energy = -(0.5 * np.einsum("si,ij,sj->s", states, J, states) + states @ h)
    lowest = states[np.isclose(energy, energy.min())]
    return {tuple(int(bit) for bit in (s + 1) // 2) for s in lowest}


def test_full_adder_ground_states_are_its_truth_table():
    gate = FullAdder()
    assert np.array_equal(gate.J, gate.J.T)
    assert ground_states(gate.J, gate.h) == {
        (a, b, c, (a + b + c) % 2, (a + b + c) // 2)
        for a, b, c in itertools.product([0, 1], repeat=3)
    }


def build(setup):
    @psl.module
    class Circuit:
        def __init__(self):
            setup(self)

    return Circuit()


def assert_formats_agree(circuit):
    J, h = circuit.synthesize(format="dense")
    J_sparse, h_sparse = circuit.synthesize(format="sparse")
    J_filled, h_filled = np.zeros_like(J), np.zeros_like(h)
    for i, row in J_sparse.items():
        for j, weight in row.items():
            J_filled[i, j] = weight
    for i, bias in h_sparse.items():
        h_filled[i] = bias
    assert np.allclose(J, J_filled)
    assert np.allclose(h, h_filled)


def test_gates_sharing_two_ports_add_their_couplings():
    def setup(self):
        self.and_gate = ANDGate()
        self.or_gate = ORGate()
        self.and_gate.input1.connect(self.or_gate.input1, psl.NoCopyConnection)
        self.and_gate.input2.connect(self.or_gate.input2, psl.NoCopyConnection)

    circuit = build(setup)
    J, h = circuit.synthesize(format="dense")
    assert ground_states(J, h) == {
        (a, b, a & b, a | b) for a, b in itertools.product([0, 1], repeat=2)
    }
    assert_formats_agree(circuit)


@pytest.mark.parametrize("source", ["driver", "loads"])
def test_no_copy_fan_out(source):
    """One output feeds two gates, whichever side calls connect()."""

    def setup(self):
        self.driver = ANDGate()
        self.load1 = ANDGate()
        self.load2 = ORGate()
        for load in (self.load1, self.load2):
            if source == "driver":
                self.driver.output.connect(load.input1, psl.NoCopyConnection)
            else:
                load.input1.connect(self.driver.output, psl.NoCopyConnection)

    circuit = build(setup)
    J, h = circuit.synthesize(format="dense")
    assert J.shape == (7, 7)  # 3 gates x 3 ports, 3 of them being one p-bit
    order = [
        circuit.driver.input1,
        circuit.driver.input2,
        circuit.load1.input2,
        circuit.load2.input2,
        circuit.driver.output,
        circuit.load1.output,
        circuit.load2.output,
    ]
    idx = [port.global_index for port in order]
    assert sorted(idx) == list(range(7))
    assert ground_states(J[np.ix_(idx, idx)], h[idx]) == {
        (a, b, c, d, a & b, a & b & c, (a & b) | d)
        for a, b, c, d in itertools.product([0, 1], repeat=4)
    }
    assert_formats_agree(circuit)


def test_copy_fan_out_keeps_every_connection():
    def setup(self):
        self.driver = ANDGate()
        self.load1 = ANDGate()
        self.load2 = ANDGate()
        self.driver.output.connect(self.load1.input1, psl.VanillaCopyConnection)
        self.driver.output.connect(
            self.load2.input1, psl.WeightedCopyConnection(weight=0.5)
        )

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    out = circuit.driver.output.global_index
    assert J[out, circuit.load1.input1.global_index] == 1.0
    assert J[out, circuit.load2.input1.global_index] == 0.5
    assert_formats_agree(circuit)


def test_reconnecting_replaces_the_earlier_connection():
    def setup(self):
        self.gate1 = ANDGate()
        self.gate2 = ANDGate()
        for weight in (1.0, 0.5):
            self.gate1.output.connect(
                self.gate2.input1, psl.WeightedCopyConnection(weight=weight)
            )

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    i = circuit.gate1.output.global_index
    j = circuit.gate2.input1.global_index
    assert J[i, j] == J[j, i] == 0.5


@psl.pcircuit(n_pbits=2)
class Wire:
    """Picklable by name, unlike the gates, whose class is wrapped."""

    left = psl.Port("left")
    right = psl.Port("right")


Wire.__qualname__ = "Wire"
Wire.__module__ = __name__


def connect_cycle(gate1, gate2, out, in1, in2):
    """gate1.out -> gate2.in1 and gate2.in2 -> gate1.out."""
    source = getattr(gate1, out)
    source.connect(getattr(gate2, in1), psl.NoCopyConnection)
    getattr(gate2, in2).connect(source, psl.NoCopyConnection)


def test_deepcopy_of_cyclic_connections():
    def setup(self):
        self.gate1 = ANDGate()
        self.gate2 = ANDGate()
        connect_cycle(self.gate1, self.gate2, "output", "input1", "input2")

    circuit = build(setup)
    J, h = circuit.synthesize(format="dense")
    J_copy, h_copy = copy.deepcopy(circuit).synthesize(format="dense")
    assert np.array_equal(J, J_copy)
    assert np.array_equal(h, h_copy)


def test_pickle_of_cyclic_connections():
    wire1, wire2 = Wire(), Wire()
    connect_cycle(wire1, wire2, "right", "left", "right")

    restored = pickle.loads(pickle.dumps(wire1))
    (target, strategy), = restored.right._connections
    assert target.name == "left"
    assert isinstance(strategy, psl.NoCopyConnection)
    assert target.circuit.right._connections[0][0] is restored.right


def test_sparse_copy_from_port_without_couplings():
    @psl.module
    class Wrapper:
        result = psl.Port("result")

        def __init__(self):
            self.gate = ANDGate()
            self.result.connect(self.gate.output, psl.VanillaCopyConnection)

    assert_formats_agree(Wrapper())


def test_aliased_gate_is_counted_once():
    def setup(self):
        self.gate = ANDGate()
        self.alias = self.gate

    J, h = build(setup).synthesize(format="dense")
    assert np.array_equal(J, ANDGate.J)
    assert np.array_equal(h, ANDGate.h)


def test_equal_gates_are_both_registered():
    @psl.pcircuit(n_pbits=1)
    @dataclass
    class Bit:
        label: str = "bit"
        port = psl.Port("port")

    @psl.module
    class Pair:
        def __init__(self):
            self.bit1, self.bit2 = Bit(), Bit()

    @psl.module
    class Nested:
        def __init__(self):
            self.pair = Pair()

    pair = Pair()
    assert pair.bit1 == pair.bit2
    for circuit in (pair, Nested()):
        J, _ = circuit.synthesize(format="dense")
        assert J.shape == (2, 2)


@pytest.mark.parametrize(
    "strategy, weight",
    [(psl.VanillaCopyConnection(), 1.0), (psl.WeightedCopyConnection(0.5), 0.5)],
)
def test_connection_declared_from_both_ends_counts_once(strategy, weight):
    def setup(self):
        self.gate1 = ANDGate()
        self.gate2 = ANDGate()
        self.gate1.output.connect(self.gate2.input1, strategy)
        self.gate2.input1.connect(self.gate1.output, strategy)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    i = circuit.gate1.output.global_index
    j = circuit.gate2.input1.global_index
    assert J[i, j] == J[j, i] == weight
    assert_formats_agree(circuit)


class CustomConnection(psl.ConnectionStrategy):
    """Couples one way only, and leaves index assignment to the base class."""

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        return super().assign_global_index(
            source_port, target_port, port_count, port_to_global
        )

    def synthesize_connection_sparse(self, source_idx, target_idx, J_global):
        J_global.setdefault(source_idx, {})[target_idx] = 2.0

    def synthesize_connection_dense(self, source_idx, target_idx, J_global):
        J_global[source_idx, target_idx] = 2.0


class CustomSharedConnection(CustomConnection):
    """Shares one index, without deriving from NoCopyConnection."""

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        for port in (source_port, target_port):
            port.global_index = port_count
            port_to_global[port] = port_count
        return port_count + source_port.width


@pytest.mark.parametrize("source", ["driver", "loads"])
def test_custom_strategy_can_share_an_index(source):
    def setup(self):
        self.driver = ANDGate()
        self.load1 = ANDGate()
        self.load2 = ANDGate()
        for load in (self.load1, self.load2):
            ends = [self.driver.output, load.input1]
            if source == "loads":
                ends.reverse()
            ends[0].connect(ends[1], CustomSharedConnection)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    assert J.shape == (7, 7)
    shared = {circuit.driver.output.global_index, circuit.load1.input1.global_index,
              circuit.load2.input1.global_index}
    assert len(shared) == 1
    assert_formats_agree(circuit)


def test_custom_one_way_strategy_keeps_both_directions():
    def setup(self):
        self.gate1 = ANDGate()
        self.gate2 = ANDGate()
        self.gate1.output.connect(self.gate2.input1, CustomConnection)
        self.gate2.input1.connect(self.gate1.output, CustomConnection)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    assert J.shape == (6, 6)
    i = circuit.gate1.output.global_index
    j = circuit.gate2.input1.global_index
    assert J[i, j] == J[j, i] == 2.0
    assert_formats_agree(circuit)


def test_unpickling_ports_from_before_connections_was_a_list():
    wire1, wire2 = Wire(), Wire()
    wire1.right.connect(wire2.left, psl.NoCopyConnection)
    for wire in (wire1, wire2):
        for port in (wire.left, wire.right):
            # What such ports hold: an unused dict next to the attributes
            # _connected_port and _connection_strategy, set by connect().
            port._connections = {}

    restored1, restored2 = pickle.loads(pickle.dumps((wire1, wire2)))

    def setup(self):
        self.wire1, self.wire2 = restored1, restored2

    J, _ = build(setup).synthesize(format="dense")
    assert J.shape == (3, 3)
    assert restored1.right.global_index == restored2.left.global_index
    assert restored2.right._connections == []


class ReuseTargetConnection(CustomConnection):
    """Joins the target if it already has an index."""

    def __init__(self):
        self.seen = []

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        self.seen.append((port_count, len(port_to_global)))
        if target_port not in port_to_global:
            return super().assign_global_index(
                source_port, target_port, port_count, port_to_global
            )
        source_port.global_index = target_port.global_index
        port_to_global[source_port] = target_port.global_index
        return port_count


def test_custom_strategy_sees_the_allocation_state():
    strategy = ReuseTargetConnection()

    def setup(self):
        self.gate1 = ANDGate()
        self.gate2 = ANDGate()
        self.gate2.input1.connect(self.gate1.output, strategy)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    assert strategy.seen == [(3, 3)]
    assert J.shape == (5, 5)
    assert circuit.gate2.input1.global_index == circuit.gate1.output.global_index


def test_custom_strategy_merges_ports_that_both_have_an_index():
    """gate3.input1 is placed with gate1, then turns out to share gate2's."""

    def setup(self):
        self.gate1 = ANDGate()
        self.gate2 = ANDGate()
        self.gate3 = ANDGate()
        self.gate1.output.connect(self.gate3.input1, psl.NoCopyConnection)
        self.gate3.input1.connect(self.gate2.output, CustomSharedConnection)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    gates = (circuit.gate1, circuit.gate2, circuit.gate3)
    indices = {p.global_index for g in gates for p in (g.input1, g.input2, g.output)}
    assert J.shape == (7, 7)
    assert indices == set(range(7))
    assert (circuit.gate1.output.global_index == circuit.gate2.output.global_index
            == circuit.gate3.input1.global_index)
    assert_formats_agree(circuit)


def test_custom_strategy_next_to_no_copy_leaves_no_gap():
    """The same two ports, linked by a different strategy from each end."""

    def setup(self):
        self.gate1 = ANDGate()
        self.gate2 = ANDGate()
        self.gate1.output.connect(self.gate2.input1, CustomConnection)
        self.gate2.input1.connect(self.gate1.output, psl.NoCopyConnection)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    assert J.shape == (5, 5)
    assert circuit.gate1.output.global_index == circuit.gate2.input1.global_index == 2


class AssignUnassignedConnection(CustomConnection):
    """Gives each end that has no index one of its own."""

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        for port in (source_port, target_port):
            if port not in port_to_global:
                port.global_index = port_to_global[port] = port_count
                port_count += port.width
        return port_count


class AssignBothConnection(CustomConnection):
    """Gives both ends a new index, even if they have one already."""

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        for port in (source_port, target_port):
            port.global_index = port_to_global[port] = port_count
            port_count += port.width
        return port_count


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("strategy", [AssignUnassignedConnection, AssignBothConnection])
def test_custom_indices_for_ports_that_no_copy_links(strategy, width):
    """The strategy hands out two indices, but the ports are one p-bit."""

    @psl.pcircuit(n_pbits=width)
    class Bit:
        port = psl.Port("port", width=width)

    def setup(self):
        self.bit1, self.bit2, self.bit3 = Bit(), Bit(), Bit()
        self.bit1.port.connect(self.bit2.port, strategy)
        self.bit2.port.connect(self.bit1.port, psl.NoCopyConnection)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    assert J.shape == (2 * width, 2 * width)
    assert circuit.bit1.port.global_index == circuit.bit2.port.global_index == 0
    assert circuit.bit3.port.global_index == width


def test_new_index_for_a_placed_port_leaves_no_gap():
    """gate1.output is placed by its first connection and stays there."""

    def setup(self):
        self.gate1 = ANDGate()
        self.gate2 = ANDGate()
        self.gate1.output.connect(self.gate2.input1, AssignBothConnection)
        self.gate1.output.connect(self.gate2.input2, AssignBothConnection)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    gates = (circuit.gate1, circuit.gate2)
    indices = [p.global_index for g in gates for p in (g.input1, g.input2, g.output)]
    assert J.shape == (6, 6)
    assert sorted(indices) == list(range(6))


class CountingMap(context._IndexMap):
    """Counts how often all of its entries are read."""

    scans = 0

    def values(self):
        CountingMap.scans += 1
        return super().values()

    def items(self):
        CountingMap.scans += 1
        return super().items()

    def __iter__(self):
        CountingMap.scans += 1
        return super().__iter__()


@pytest.mark.parametrize("layout", ["pairs", "star", "merges"])
@pytest.mark.parametrize("strategy", [
    CustomConnection, CustomSharedConnection, AssignUnassignedConnection,
    AssignBothConnection, ReuseTargetConnection,
])
def test_custom_index_allocation_does_not_scan_every_port(monkeypatch, strategy, layout):
    """One scan per connection would make synthesis quadratic."""

    monkeypatch.setattr(context, "_IndexMap", CountingMap)

    def scans(n):
        def setup(self):
            gates = [ANDGate() for _ in range(n)]
            for i, gate in enumerate(gates):
                setattr(self, f"gate{i}", gate)
            if layout == "pairs":
                ends = zip(gates[::2], gates[1::2])
            else:
                ends = [(gate, gates[0]) for gate in gates[1:]]
            for source, target in ends:
                if layout == "merges":  # both ends have an index by then
                    source.input1.connect(source.input2, CustomConnection)
                    source.input2.connect(target.output, strategy)
                source.input1.connect(target.output, strategy)

        circuit = build(setup)
        CountingMap.scans = 0
        J, _ = circuit.synthesize(format="dense")
        assert set(circuit._context.port_to_global.values()) == set(range(len(J)))
        return CountingMap.scans

    assert scans(4) == scans(12) > 0


class SharedByThreeConnection(CustomConnection):
    """Places a third port along with the two it connects."""

    def __init__(self, third):
        self.third = third

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        for port in (source_port, target_port, self.third):
            port.global_index = port_to_global[port] = port_count
        return port_count + source_port.width


def test_custom_strategy_can_place_a_third_port():
    """gate1.output already has an index when gate3 is given the new one."""

    def setup(self):
        self.gate1, self.gate2, self.gate3 = ANDGate(), ANDGate(), ANDGate()
        self.gate1.output.connect(self.gate2.input1, CustomSharedConnection)
        self.gate1.output.connect(
            self.gate2.input2, SharedByThreeConnection(self.gate3.output))

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    gates = (circuit.gate1, circuit.gate2, circuit.gate3)
    indices = {p.global_index for g in gates for p in (g.input1, g.input2, g.output)}
    assert indices == set(range(len(J)))


@psl.pcircuit(n_pbits=1)
class Bit:
    port = psl.Port("port")


def build_bits(n, link):
    def setup(self):
        self.bits = [Bit() for _ in range(n)]
        for i, bit in enumerate(self.bits):
            setattr(self, f"bit{i}", bit)
        link(*(bit.port for bit in self.bits))

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    assert_formats_agree(circuit)
    return len(J), [bit.port.global_index for bit in circuit.bits]


def test_custom_strategy_can_move_a_placed_third_port():
    """b has an index of its own when it is made to share one with a and c."""

    def link(a, b, c):
        a.connect(b, AssignBothConnection)
        a.connect(c, SharedByThreeConnection(b))

    assert build_bits(3, link) == (1, [0, 0, 0])


class MoveThirdConnection(CustomConnection):
    """Moves a third port to a new index and leaves the two ends alone."""

    def __init__(self, third):
        self.third = third

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        self.third.global_index = port_to_global[self.third] = port_count
        return port_count + source_port.width


def test_moving_a_third_port_keeps_its_no_copy_links():
    def link(a, b, c, d):
        a.connect(b, psl.NoCopyConnection)
        c.connect(d, MoveThirdConnection(b))

    assert build_bits(4, link) == (3, [0, 0, 1, 2])


def test_moving_a_third_port_twice_leaves_no_gap():
    def link(a, b, c):
        a.connect(b, MoveThirdConnection(c))
        b.connect(a, MoveThirdConnection(c))

    size, indices = build_bits(3, link)
    assert size == 3
    assert sorted(indices) == [0, 1, 2]


def test_no_copy_link_to_a_third_port_keeps_its_index():
    """c gets its index with a and b, before its link to d is followed."""

    def link(a, b, c, d):
        a.connect(b, SharedByThreeConnection(c))
        d.connect(c, psl.NoCopyConnection)

    assert build_bits(4, link) == (1, [0, 0, 0, 0])


class ShareIfConnection(CustomConnection):
    """Shares an index only if two other ports already do."""

    def __init__(self, port1, port2):
        self.others = port1, port2

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        port1, port2 = self.others
        same = port_to_global[port1] == port_to_global[port2]
        assert same == (port1.global_index == port2.global_index)
        strategy = CustomSharedConnection if same else AssignBothConnection
        return strategy().assign_global_index(
            source_port, target_port, port_count, port_to_global)


@pytest.mark.parametrize("n_others", [1, 3])
def test_custom_strategy_sees_merged_indices(n_others):
    """a and b get separate indices, then c joins both. That also changes the
    index of a port that is no end of any of these connections."""

    def link(a, b, c, d, e, *others):
        a.connect(b, AssignBothConnection)
        for other in others:  # with 3 of them, b's group is the larger one
            b.connect(other, CustomSharedConnection)
        c.connect(a, CustomSharedConnection)
        c.connect(b, CustomSharedConnection)
        d.connect(e, ShareIfConnection(a, others[-1]))

    assert build_bits(5 + n_others, link) == (2, [0, 0, 0, 1, 1] + [0] * n_others)


def test_custom_strategy_sees_no_copy_links_of_a_moved_port():
    def link(a, b, c, d, e, f):
        a.connect(b, psl.NoCopyConnection)
        c.connect(d, MoveThirdConnection(b))
        e.connect(f, ShareIfConnection(a, b))

    assert build_bits(6, link) == (4, [0, 0, 1, 2, 3, 3])


def write_item(mapping, port, index):
    mapping[port] = index


def write_ior(mapping, port, index):
    mapping |= {port: index}


def write_setdefault(mapping, port, index):
    mapping.pop(port, None)
    mapping.setdefault(port, index)


def write_after_delete(mapping, port, index):
    if port in mapping:
        del mapping[port]
    mapping.update([(port, index)])


@pytest.mark.parametrize("write", [
    write_item,
    lambda mapping, port, index: mapping.update({port: index}),
    write_ior,
    write_setdefault,
    write_after_delete,
])
@pytest.mark.parametrize("set_attribute", [True, False])
def test_every_way_to_write_the_mapping_is_tracked(set_attribute, write):
    class MoveThird(MoveThirdConnection):
        def assign_global_index(self, source, target, port_count, port_to_global):
            write(port_to_global, self.third, port_count)
            if set_attribute:
                self.third.global_index = port_count
            return port_count + source.width

    def link(a, b, c):
        a.connect(b, MoveThird(c))
        b.connect(a, MoveThird(c))

    size, indices = build_bits(3, link)
    assert size == 3
    assert sorted(indices) == [0, 1, 2]


def test_custom_strategy_that_does_not_count_an_ignored_index():
    """a keeps its index, so the strategy reports that none was used."""

    class Uncounted(CustomConnection):
        def assign_global_index(self, source, target, port_count, port_to_global):
            source.global_index = port_to_global[source] = port_count
            return port_count

    def link(a, b, c):
        a.connect(b, CustomConnection)
        a.connect(c, Uncounted)

    assert build_bits(3, link) == (3, [0, 1, 2])


@pytest.mark.parametrize("strategy", [
    None, psl.NoCopyConnection, CustomSharedConnection, AssignBothConnection])
def test_wide_ports_do_not_take_memory_per_bit(strategy):
    width = 250_000

    @psl.module
    class Wide:
        port1 = psl.Port("port1", width=width)
        port2 = psl.Port("port2", width=width)

        def __init__(self):
            if strategy is not None:
                self.port1.connect(self.port2, strategy)

    ctx = Wide()._context
    tracemalloc.start()
    try:
        size = ctx.assign_global_indices()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    shares = strategy in (psl.NoCopyConnection, CustomSharedConnection)
    assert size == (width if shares else 2 * width)
    assert peak < 100_000


def make_bus(bias):
    @psl.pcircuit(n_pbits=len(bias))
    class Bus:
        J = np.zeros((len(bias), len(bias)))
        h = np.array(bias, dtype=float).reshape(-1, 1)
        port = psl.Port("port", width=len(bias))

    return Bus()


class TapConnection(CustomConnection):
    """Gives both ends an index, and puts a third port on a bit of the source."""

    def __init__(self, tap, bit, tap_first=False):
        self.tap, self.bit, self.tap_first = tap, bit, tap_first

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        if source_port in port_to_global:
            start = port_to_global[source_port]
        else:
            start, port_count = port_count, port_count + source_port.width
        writes = [(source_port, start), (self.tap, start + self.bit)]
        if target_port not in port_to_global:
            writes.append((target_port, port_count))
            port_count += target_port.width
        for port, index in reversed(writes) if self.tap_first else writes:
            port.global_index = port_to_global[port] = index
        return port_count

    def synthesize_connection_sparse(self, source_idx, target_idx, J_global):
        pass

    def synthesize_connection_dense(self, source_idx, target_idx, J_global):
        pass


def build_buses(biases, link):
    def setup(self):
        self.buses = [make_bus(bias) for bias in biases]
        for i, bus in enumerate(self.buses):
            setattr(self, f"bus{i}", bus)
        link(*(bus.port for bus in self.buses))

    circuit = build(setup)
    _, h = circuit.synthesize(format="dense")
    assert_formats_agree(circuit)
    return h.ravel().tolist()


@pytest.mark.parametrize("tap_first", [False, True])
@pytest.mark.parametrize("bit, expected", [(0, [17, 2, 4, 8]), (1, [1, 18, 4, 8])])
def test_one_bit_port_on_a_bus_keeps_the_other_bits_apart(bit, expected, tap_first):
    def link(bus1, bus2, single):
        bus1.connect(bus2, TapConnection(single, bit, tap_first))

    assert build_buses([[1, 2], [4, 8], [16]], link) == expected


@pytest.mark.parametrize("bit", [0, 1])
@pytest.mark.parametrize("merge_again", [False, True])
def test_one_bit_port_on_a_merged_bus(merge_again, bit):
    """bus1 joins a larger group, which was placed after it, and is tapped then."""

    class TapPlacedBus(CustomConnection):
        def __init__(self, single):
            self.single = single

        def assign_global_index(self, source, target, port_count, port_to_global):
            single = self.single
            single.global_index = port_to_global[single] = port_to_global[target] + bit
            return super().assign_global_index(source, target, port_count, port_to_global)

    def link(bus1, bus2, bus3, spare, single):
        bus1.connect(spare, AssignBothConnection)
        bus2.connect(bus3, CustomSharedConnection)
        bus3.connect(bus1, CustomSharedConnection)
        spare.connect(bus1, TapPlacedBus(single))
        if merge_again:
            spare.connect(bus2, CustomSharedConnection)

    h = build_buses([[1, 2], [4, 8], [16, 32], [1024, 2048], [256]], link)
    bus = [21, 42]
    bus[bit] += 256
    assert h == ([bus[0] + 1024, bus[1] + 2048] if merge_again else [*bus, 1024, 2048])


@pytest.mark.parametrize("strategy", [CustomSharedConnection, psl.NoCopyConnection])
@pytest.mark.parametrize("bit, expected", [(0, [25, 2]), (1, [1, 26])])
def test_sharing_a_port_that_is_on_a_bus_keeps_it_there(bit, expected, strategy):
    """The other port was placed first, but it is the one that can move."""

    def link(first, other, bus, spare, single, last):
        first.connect(other, CustomConnection)
        bus.connect(spare, TapConnection(single, bit))
        single.connect(first, strategy)

    h = build_buses([[8], [32], [1, 2], [64, 128], [16], [256]], link)
    assert sorted(h) == sorted([*expected, 32, 64, 128, 256])


def test_sharing_with_a_one_bit_port_moves_it_to_the_bus():
    """The bus needs two consecutive bits, so it can't join the earlier port."""

    class ShareFirstBit(CustomConnection):
        def __init__(self, bus):
            self.bus = bus

        def assign_global_index(self, source, target, port_count, port_to_global):
            for port in (source, target, self.bus):
                port.global_index = port_to_global[port] = port_count
            return port_count + self.bus.width

    def link(single, other, late, bus):
        single.connect(other, CustomConnection)
        late.connect(single, ShareFirstBit(bus))

    assert build_buses([[1], [2], [4], [8, 16]], link) == [13, 16, 2]


def test_mapping_behaves_like_a_dict():
    """Strategies may use any dict method, including popitem(), last in first out."""
    rng = random.Random(0)
    ports = [Bit().port for _ in range(8)]

    def result(mapping, action):
        try:
            return action(mapping)
        except KeyError:
            return KeyError

    def ior(mapping, items):
        mapping |= items

    for _ in range(200):
        tracked, plain = context._IndexMap(), {}
        for _ in range(20):
            port, index = rng.choice(ports), rng.randrange(20)
            items = {p: rng.randrange(20) for p in rng.sample(ports, 2)}
            action = rng.choice([
                lambda m: m.__setitem__(port, index),
                lambda m: m.__delitem__(port),
                lambda m: m.setdefault(port, index),
                lambda m: m.pop(port),
                lambda m: m.pop(port, None),
                lambda m: m.popitem(),
                lambda m: m.update(items),
                lambda m: m.update(list(items.items())),
                lambda m: ior(m, items),
                lambda m: m.clear() if index == 0 else None,
            ])
            tracked.changes, before = {}, dict(plain)
            assert result(tracked, action) == result(plain, action)
            assert list(tracked.items()) == list(plain.items())
            for p in ports:
                if plain.get(p) != before.get(p):
                    assert tracked.changes[p] == before.get(p)
                elif p not in before:
                    assert p not in tracked.changes


class PlaceConnection(CustomConnection):
    """Puts each port on a bit of another one, or on its own index. The entries
    (port, other port, bit) decide on the indices, and order on who is written
    to the mapping first."""

    def __init__(self, *entries, order=None):
        self.entries = entries
        self.order = range(len(entries)) if order is None else order

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        starts = dict(port_to_global)
        for _, base, _ in self.entries:
            if base not in starts:
                starts[base] = port_count
                port_count += base.width
        for i in self.order:
            port, base, bit = self.entries[i]
            port.global_index = port_to_global[port] = starts[base] + bit
        return port_count

    def synthesize_connection_sparse(self, source_idx, target_idx, J_global):
        pass

    def synthesize_connection_dense(self, source_idx, target_idx, J_global):
        pass


@pytest.mark.parametrize("strategy", [CustomSharedConnection, psl.NoCopyConnection])
@pytest.mark.parametrize("bits", [(0,), (1,), (None, 0), (None, 1), (0, 0), (0, 1), (1, 0), (1, 1)])
def test_merging_buses_with_ports_on_them(bits, strategy):
    """The ports stay on their bits, whatever is written first."""
    n_entries = 2 + sum(bit is not None for bit in bits)

    expected = [5, 10]
    apart = []
    for tap, bias in enumerate([16, 32]):
        if tap < len(bits) and bits[tap] is not None:
            expected[bits[tap]] += bias
        else:
            apart.append(bias)

    for order in itertools.permutations(range(n_entries)):
        def link(bus1, bus2, *taps):
            entries = [(bus1, bus1, 0), (bus2, bus2, 0)]
            entries += [(tap, bus, bit) for tap, bus, bit in zip(taps, (bus1, bus2), bits)
                        if bit is not None]
            bus1.connect(bus2, PlaceConnection(*entries, order=order))
            bus2.connect(bus1, strategy)

        assert build_buses([[1, 2], [4, 8], [16], [32]], link) == expected + apart, order


@pytest.mark.parametrize("bits", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_putting_placed_ports_on_merged_buses(bits):
    expected = [5, 10]
    expected[bits[0]] += 16
    expected[bits[1]] += 32

    for order in itertools.permutations(range(3)):
        def link(bus1, bus2, tap1, tap2, late1, late2):
            bus1.connect(bus2, CustomSharedConnection)
            for bus, tap, bit, late in ((bus1, tap1, bits[0], late1),
                                        (bus2, tap2, bits[1], late2)):
                late.connect(tap, PlaceConnection(
                    (bus, bus, 0), (tap, bus, bit), (late, late, 0), order=order))

        h = build_buses([[1, 2], [4, 8], [16], [32], [64], [128]], link)
        assert h == expected + [64, 128], order


def test_lining_up_buses_that_overlap_partly():
    """The port is the second bit of one bus and the first bit of the other,
    so that together they need three indices."""

    def link(bus1, bus2, tap1, tap2, spare):
        bus1.connect(bus2, PlaceConnection(
            (bus1, bus1, 0), (tap1, bus1, 1), (bus2, bus2, 0), (tap2, bus2, 0)))
        spare.connect(tap1, CustomConnection)
        tap2.connect(tap1, psl.NoCopyConnection)

    assert build_buses([[1, 2], [4, 8], [16], [32], [64]], link) == [1, 54, 8, 64]


def test_port_that_has_an_index_can_be_put_on_a_bus():
    """It takes the port along that shares its index."""

    def link(single, other, spare, bus):
        single.connect(other, CustomSharedConnection)
        spare.connect(single, PlaceConnection(
            (spare, spare, 0), (bus, bus, 0), (single, bus, 1)))

    assert build_buses([[1], [2], [4], [8, 16]], link) == [8, 19, 4]


def test_two_bits_of_one_port_cannot_share_an_index():
    def link(bus, other, tap1, tap2):
        bus.connect(other, PlaceConnection(
            (bus, bus, 0), (tap1, bus, 0), (tap2, bus, 1), (other, other, 0)))
        tap1.connect(tap2, psl.NoCopyConnection)

    with pytest.raises(ValueError, match="same port"):
        build_buses([[1, 2], [4, 8], [16], [32]], link)


def test_ports_on_a_bus_are_apart_once_it_moves_away():
    def link(spare1, spare2, bus, tap1, tap2):
        spare1.connect(spare2, PlaceConnection(
            (bus, bus, 0), (tap1, bus, 0), (tap2, bus, 1), (spare1, spare1, 0)))
        spare2.connect(spare1, MoveThirdConnection(bus))
        tap1.connect(tap2, CustomSharedConnection)

    h = build_buses([[1], [2], [4, 8], [16], [32]], link)
    assert sorted(h) == [1, 2, 4, 8, 48]


def test_one_bit_port_that_replaces_a_bus_takes_one_index():
    class Replace(CustomConnection):
        """Moves a bus to new indices, and puts another port where it was."""

        def __init__(self, bus, single):
            self.bus, self.single = bus, single

        def assign_global_index(self, source, target, port_count, port_to_global):
            for port, index in (self.single, port_to_global[self.bus]), (self.bus, port_count):
                port.global_index = port_to_global[port] = index
            return port_count + self.bus.width

    def link(first, second, bus, single):
        first.connect(second, PlaceConnection((first, first, 0), (bus, bus, 0)))
        second.connect(first, Replace(bus, single))

    h = build_buses([[1], [2], [4, 8], [16]], link)
    assert sorted(h) == [1, 2, 4, 8, 16]


class SetIndexConnection(CustomConnection):
    """Gives any ports the indices it is told to."""

    def __init__(self, indices, attribute=True, mapping=True):
        self.indices, self.attribute, self.mapping = indices, attribute, mapping

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        for port, index in self.indices:
            if self.attribute:
                port.global_index = index
            if self.mapping:
                port_to_global[port] = index
        return max([port_count, *(index + port.width for port, index in self.indices)])


BY_MAPPING_OR_ATTRIBUTE = pytest.mark.parametrize(
    "how", [{}, {"attribute": False}, {"mapping": False}])


@BY_MAPPING_OR_ATTRIBUTE
@pytest.mark.parametrize("before, after, expected", [
    # The second bus leaves the first one, and joins the third.
    ([0, 0, 1, 2], {1: 1}, [1, 22, 40, 64]),
    # The same downwards: the third bus joins the other two.
    ([0, 0, 1, 2], {3: 1}, [5, 58, 64]),
    # The third bus moves away while the second one comes.
    ([0, 0, 1, 2], {1: 1, 3: 3}, [1, 22, 8, 32, 64]),
    ([0, 0, 1, 2], {1: 2, 3: 0}, [33, 82, 4, 8]),
    # Nothing stays at the index that the second bus leaves.
    ([4, 0, 6, 2], {1: 1}, [4, 40, 64, 1, 2, 16]),
    ([4, 0, 5, 2], {1: 1, 3: 3}, [4, 8, 32, 65, 18]),
])
def test_shifting_buses_across_each_other(before, after, expected, how):
    """The buses share the indices on which they overlap, and no others."""

    def link(end1, end2, *buses):
        end1.connect(end2, SetIndexConnection(
            [(end1, 0), (end2, 1), *((bus, 2 + x) for bus, x in zip(buses, before))]))
        end2.connect(end1, SetIndexConnection(
            [(buses[i], 2 + x) for i, x in after.items()], **how))

    h = build_buses([[128], [256], [1, 2], [4, 8], [16], [32, 64]], link)
    assert h == [128, 256, *expected]


@BY_MAPPING_OR_ATTRIBUTE
def test_moved_ports_share_the_indices_on_which_they_overlap(how):
    """Compare random moves with the positions the strategies ask for."""
    rng = random.Random(0)

    for _ in range(50):
        widths = [rng.choice((1, 2, 3, 5)) for _ in range(6)]
        starts = [rng.randint(0, 9) for _ in widths]
        moved = {i: max(0, starts[i] + rng.randint(-3, 3)) for i in rng.sample(range(6), 3)}
        used = {start + bit for i, width in enumerate(widths)
                for start in (starts[i], moved.get(i, starts[i])) for bit in range(width)}
        expected = [0] * 22
        biases = []
        for i, width in enumerate(widths):
            biases.append([8 ** i] * width)
            for bit in range(width):
                expected[moved.get(i, starts[i]) + bit] += 8 ** i
        # Only an index that no port was ever given is kept without any port.
        expected = [x for i, x in enumerate(expected) if x or i not in used]

        def link(end1, end2, *buses):
            end1.connect(end2, SetIndexConnection(
                [*zip(buses, starts), (end1, 20), (end2, 21)]))
            end2.connect(end1, SetIndexConnection(
                [(buses[i], x) for i, x in moved.items()], **how))

        assert build_buses([[0], [0], *biases], link) == expected


def test_new_index_on_its_own_bits_is_ignored():
    """The first bus keeps its index, as no other port has the new one."""

    def link(bus1, bus2):
        bus1.connect(bus2, AssignBothConnection)
        bus2.connect(bus1, SetIndexConnection([(bus1, 1)]))

    assert build_buses([[1, 2], [4, 8]], link) == [1, 2, 4, 8]


def link_shifted(bus1, bus2, tap, end1, end2):
    """The second bus starts on the first one, and is then shifted by one."""
    bus1.connect(bus2, SetIndexConnection(
        [(bus1, 0), (bus2, 0), (tap, 1), (end1, 2), (end2, 3)]))
    end1.connect(end2, SetIndexConnection([(bus2, 1)]))


@pytest.mark.parametrize("link, starts", [
    (lambda *ports: ports[3].connect(ports[4], CustomSharedConnection), [0, 2, 4, 5, 5]),
    (lambda *ports: ports[3].connect(ports[4], psl.NoCopyConnection), [0, 2, 4, 5, 5]),
    (link_shifted, [0, 1, 1, 2, 3]),
])
def test_assigning_indices_again_changes_nothing(link, starts):
    """Strategies start from scratch, and not from the previous result."""
    ctx = context.ModuleContext()
    ports = [make_bus([1] * width).port for width in (2, 2, 1, 1, 1)]
    for port in ports:
        ctx.register_instance(port.circuit)
    link(*ports)

    for _ in range(3):
        assert ctx.assign_global_indices() == max(starts) + 1
        assert [port.global_index for port in ports] == starts
        assert ctx.port_to_global == dict(zip(ports, starts))


@BY_MAPPING_OR_ATTRIBUTE
@pytest.mark.parametrize("read, expected", [
    (None, [1, 2, 12, 16]),
    (lambda port, port_to_global: port.global_index, [1, 2, 28]),
    (lambda port, port_to_global: port_to_global[port], [1, 2, 28]),
])
def test_next_strategy_sees_where_a_port_was_moved(read, expected, how):
    """It is connected to the moved port, and does nothing or joins it."""

    class Join(CustomConnection):
        def assign_global_index(self, source, target, port_count, port_to_global):
            if read is not None:
                target.global_index = port_to_global[target] = read(source, port_to_global)
            return port_count

    def link(end1, end2, bit, moved, last):
        ports = (end1, end2, bit, moved, last)
        end1.connect(end2, SetIndexConnection([(port, i) for i, port in enumerate(ports)]))
        end2.connect(end1, SetIndexConnection([(moved, 2)], **how))
        moved.connect(last, Join)

    assert build_buses([[1], [2], [4], [8], [16]], link) == expected


@BY_MAPPING_OR_ATTRIBUTE
def test_third_port_can_get_its_first_index_either_way(how):
    def link(end1, end2, other, third):
        end1.connect(end2, SetIndexConnection([(end1, 0), (end2, 1), (third, 1)], **how))

    assert build_buses([[1], [2], [4], [8]], link) == [1, 10, 4]


@BY_MAPPING_OR_ATTRIBUTE
def test_index_from_before_a_merge_leaves_no_gap(how):
    """The bus is put where bit2 was, and so joins it at its new index."""

    def link(bit1, bit2, spare, bus):
        bit1.connect(bit2, SetIndexConnection([(bit1, 0), (bit2, 1)]))
        bit2.connect(bit1, CustomSharedConnection)
        bit2.connect(spare, SetIndexConnection([(bus, 1)], **how))

    assert build_buses([[1], [2], [16], [4, 8]], link) == [7, 8, 16]


def make_gate_module():
    return build(lambda self: setattr(self, "gate", ANDGate()))


@pytest.mark.parametrize("use_other_ports", [
    pytest.param(lambda other: other.synthesize(), id="module from before"),
    pytest.param(lambda other: make_gate_module().synthesize(), id="new module"),
    pytest.param(lambda other: (other._context.reset_indices(), other.synthesize()), id="reset"),
    pytest.param(lambda other: setattr(other.gate.output, "global_index", 5), id="set index"),
    pytest.param(lambda other: psl.Port("port", global_index=5), id="new port"),
])
def test_strategy_can_use_ports_of_other_circuits(use_other_ports):
    """They don't end up in the circuit whose indices are being assigned."""
    other = make_gate_module()

    class UseOtherPorts(CustomSharedConnection):
        def assign_global_index(self, *args):
            use_other_ports(other)
            port_count = super().assign_global_index(*args)
            use_other_ports(other)
            return port_count

    assert build_buses([[1], [2]], lambda a, b: a.connect(b, UseOtherPorts)) == [3]


def synthesize_part(*ports):
    """Synthesize a circuit with only some of the gates."""
    part = context.ModuleContext()
    for port in ports:
        part.register_instance(port.circuit)
    part.synthesize()
    return part.port_to_global


@pytest.mark.parametrize("read", [
    lambda port, port_to_global: port.global_index,
    lambda port, port_to_global: port_to_global[port],
])
@pytest.mark.parametrize("same_strategy", [True, False])
def test_synthesizing_a_part_keeps_the_indices_of_its_ports(same_strategy, read):
    """The bit is at index 1, but at index 0 on its own."""

    class SynthesizePart(CustomConnection):
        def __init__(self, port):
            self.port = port

        def assign_global_index(self, source, target, port_count, port_to_global):
            assert synthesize_part(self.port) == {self.port: 0}
            return port_count

    class JoinTarget(CustomConnection):
        def assign_global_index(self, source, target, port_count, port_to_global):
            if same_strategy:
                assert synthesize_part(target) == {target: 0}
            source.global_index = port_to_global[source] = read(target, port_to_global)
            return port_count

    def link(bus, spare, bit, single):
        bus.connect(spare, SetIndexConnection([(bus, 0), (bit, 1), (spare, 2)]))
        spare.connect(bus, SynthesizePart(bit))
        single.connect(bit, JoinTarget)

    assert build_buses([[1, 2], [4, 8], [32], [16]], link) == [1, 50, 4, 8]


def test_indices_are_kept_if_synthesizing_a_part_fails():
    class Fail(CustomConnection):
        def assign_global_index(self, *args):
            raise RuntimeError

    class TryPart(CustomConnection):
        def assign_global_index(self, source, target, port_count, port_to_global):
            with pytest.raises(RuntimeError):
                synthesize_part(target, broken)
            assert target.global_index == port_to_global[target] == 1
            return port_count

    broken = make_bus([1]).port
    broken.connect(make_bus([1]).port, Fail)

    def link(bit1, bit2, bit3):
        bit1.connect(bit2, AssignBothConnection)
        bit3.connect(bit2, TryPart)

    assert build_buses([[1], [2], [4]], link) == [1, 2, 4]


def test_writing_to_a_copy_of_a_port_has_no_effect():
    """The copy is equal to the port, but not part of the circuit."""

    class WriteToCopy(CustomSharedConnection):
        def assign_global_index(self, source, target, port_count, port_to_global):
            port_count = super().assign_global_index(source, target, port_count, port_to_global)
            copy.copy(source).global_index = 1
            return port_count

    assert build_buses([[1], [2]], lambda a, b: a.connect(b, WriteToCopy)) == [3]


@pytest.mark.parametrize("link, expected", [
    (lambda a, b, c: a.connect(copy.copy(b), psl.NoCopyConnection), [3, 4]),
    (lambda a, b, c: a.connect(copy.copy(b), CustomSharedConnection), [3, 4]),
    (lambda a, b, c: a.connect(b, SetIndexConnection(
        [(a, 0), (b, 1), (copy.copy(c), 0)], attribute=False)), [5, 2]),
])
def test_copy_of_a_port_stands_for_it(link, expected):
    """In a connection, or as key of the mapping."""
    assert build_buses([[1], [2], [4]], link) == expected


def test_couplings_to_a_copy_of_a_port():
    def setup(self):
        self.bit1, self.bit2 = Bit(), Bit()
        self.bit1.port.connect(copy.copy(self.bit2.port), psl.VanillaCopyConnection)

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    assert J.tolist() == [[0, 1], [1, 0]]
    assert_formats_agree(circuit)


@pytest.mark.parametrize("assign_twice", [False, True])
@pytest.mark.parametrize("result, format", [
    (({0: {1: 7}, 1: {0: 7}}, {0: 1, 1: 2}), "sparse"),
    (([[0, 7], [7, 0]], [[1], [2]]), "dense"),
])
def test_ports_with_the_same_name_keep_their_own_bit(result, format, assign_twice):
    circuit = make_namesakes()
    ctx = context.ModuleContext()
    ctx.register_instance(circuit)
    if assign_twice:
        assert ctx.assign_global_indices() == 2
    J, h = ctx.synthesize(format=format)
    if format == "dense":
        J, h = J.tolist(), h.tolist()
    assert (J, h) == result
    assert ctx.port_to_global == {circuit.left: 0, circuit.right: 1}
    assert (circuit.left.global_index, circuit.right.global_index) == (0, 1)


def make_namesakes():
    circuit = psl.PCircuit(2, {"left": psl.Port("bit"), "right": psl.Port("bit")})
    circuit.h = np.array([[1.0], [2.0]])
    circuit.J = np.array([[0.0, 7.0], [7.0, 0.0]])
    return circuit


def test_interface_ports_with_the_same_name():
    @psl.module
    class Circuit:
        left = psl.Port("bit")
        right = psl.Port("bit")

        def __init__(self):
            self.bus1, self.bus2 = make_bus([1]), make_bus([2])
            self.left.connect(self.bus1.port, psl.NoCopyConnection)
            self.right.connect(self.bus2.port, psl.NoCopyConnection)

    circuit = Circuit()
    _, h = circuit.synthesize(format="dense")
    assert h.ravel().tolist() == [1, 2]
    assert_formats_agree(circuit)


@pytest.mark.parametrize("make_end", [lambda port: port, copy.copy])
@pytest.mark.parametrize("strategy, biases, weights", [
    (psl.NoCopyConnection, [7], [[0]]),
    (CustomSharedConnection, [7], [[0]]),
    (psl.VanillaCopyConnection, [1, 2, 4], [[0, 7, 1], [7, 0, 1], [1, 1, 0]]),
    (psl.WeightedCopyConnection(3), [1, 2, 4], [[0, 7, 3], [7, 0, 3], [3, 3, 0]]),
])
def test_connecting_to_both_ports_with_the_same_name(strategy, biases, weights, make_end):
    def setup(self):
        self.pair, self.bus = make_namesakes(), make_bus([4])
        self.bus.port.connect(make_end(self.pair.left), strategy)
        self.bus.port.connect(make_end(self.pair.right), strategy)

    circuit = build(setup)
    J, h = circuit.synthesize(format="dense")
    assert h.ravel().tolist() == biases
    assert J.tolist() == weights
    assert_formats_agree(circuit)


def test_connecting_two_ports_with_the_same_name():
    circuit = make_namesakes()
    circuit.left.connect(circuit.right, psl.VanillaCopyConnection)
    ctx = context.ModuleContext()
    ctx.register_instance(circuit)
    assert ctx.synthesize() == ({0: {1: 8}, 1: {0: 8}}, {0: 1, 1: 2})


class CallWhileCoupling(psl.VanillaCopyConnection):
    """Calls a function each time that couplings are added."""

    def __init__(self, function):
        self.function = function

    def synthesize_connection(self, *args, **kwargs):
        self.function()
        super().synthesize_connection(*args, **kwargs)


def synthesize_with_part(part, function, format="sparse"):
    """Synthesize a circuit in which a gate of the part is at index 3, and call a
    function while its couplings are added."""
    bus, bit = make_bus([1, 2]).port, make_bus([4]).port
    bit.connect(part, CallWhileCoupling(function))
    ctx = context.ModuleContext()
    for port in (bus, bit, part):
        ctx.register_instance(port.circuit)
    J, h = ctx.synthesize(format=format)
    assert [h[i] for i in range(4)] == [1, 2, 4, 8]
    assert J[2][3] == J[3][2] == 1
    assert ctx.port_to_global == {bus: 0, bit: 2, part: 3}
    assert [port.global_index for port in (bus, bit, part)] == [0, 2, 3]


@pytest.mark.parametrize("format", ["sparse", "dense"])
def test_synthesizing_a_part_while_adding_couplings(format):
    """On its own, the part is at index 0."""
    part, calls = make_bus([8]).port, []

    def function():
        calls.append(synthesize_part(part))
        assert part.global_index == 3

    synthesize_with_part(part, function, format)
    assert calls == [{part: 0}]


def test_synthesizing_parts_of_parts_while_adding_couplings():
    part, extra, calls = make_bus([8]).port, make_bus([16]).port, []

    def inner_function():
        calls.append(synthesize_part(part))
        assert (extra.global_index, part.global_index) == (0, 1)

    def function():
        calls.append(synthesize_part(extra, part))
        assert part.global_index == 3

    extra.connect(part, CallWhileCoupling(inner_function))
    synthesize_with_part(part, function)
    assert calls == [{part: 0}, {extra: 0, part: 1}]


def test_synthesizing_a_part_that_fails_while_adding_couplings():
    part, extra, calls = make_bus([8]).port, make_bus([16]).port, []

    def fail():
        calls.append(part.global_index)
        raise RuntimeError

    def function():
        with pytest.raises(RuntimeError):
            synthesize_part(extra, part)
        calls.append(part.global_index)

    extra.connect(part, CallWhileCoupling(fail))
    synthesize_with_part(part, function)
    assert calls == [1, 3]


@pytest.mark.parametrize("width", [1, 2])
def test_ports_leave_a_bus_without_going_through_all_others(monkeypatch, width):
    """Doing so for each port that leaves would make synthesis quadratic."""

    def lookups(n):
        end1, end2, bus, *ports = (make_bus([1] * w).port for w in [width] * 2 + [4] + [width] * n)
        first = [(end1, 0), (end2, 2), (bus, 4), *((port, 4 + i % 3) for i, port in enumerate(ports))]
        connections = [SetIndexConnection(first)]
        connections += [SetIndexConnection([(port, 8 + 2 * i)]) for i, port in enumerate(ports)]
        ctx = context.ModuleContext()
        for port in (end1, end2, bus, *ports):
            ctx.register_instance(port.circuit)
        end1._connections = [(end2, connection) for connection in connections]

        count = 0
        real_hash = psl.Port.__hash__

        def counting_hash(port):
            nonlocal count
            count += 1
            return real_hash(port)

        with monkeypatch.context() as patch:
            patch.setattr(psl.Port, "__hash__", counting_hash)
            ctx.assign_global_indices()
        assert len({port.global_index for port in ports}) == n
        return count

    assert lookups(80) < 2.5 * lookups(40)
