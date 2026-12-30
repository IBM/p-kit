from .port import *
from .port import _add_coupling_sparse
from bisect import bisect_right
from collections import defaultdict
from collections.abc import MutableMapping
from functools import partial
from operator import is_
from typing import Dict, List, Tuple, Union, Any
import numpy as np


class _IndexMap(dict):
    """Global index of each port while indices are being assigned.

    Strategies write to this map too, so every kind of write is tracked. That
    makes it possible to merge two indices, or to find those no longer in use,
    without going through all ports.
    """

    # dict's own versions of these would bypass __setitem__.
    update = MutableMapping.update
    setdefault = MutableMapping.setdefault

    def __init__(self):
        super().__init__()
        # Every index given to a port -> width of the widest one.
        self.given: Dict[int, int] = {}
        self.end = 0  # the first index after those
        self.changes = None  # ports a strategy changes -> their index before
        self.overlaps = False  # whether ports of different widths may overlap
        self._inside = set()  # indices given out of order, e.g. inside a wide port
        self._ports = defaultdict(list)  # index -> ports; some may have left
        self._merged: Dict[int, int] = {}  # index -> the one that replaced it
        self._lowest: Dict[int, int] = {}  # index -> lowest one merged into it

    def __ior__(self, other):
        self.update(other)
        return self

    def __setitem__(self, port, index):
        old = self.get(port)
        if index == old:
            return
        self._note_change(port, old)
        self.give(port, index)
        self._ports[index].append(port)
        super().__setitem__(port, index)

    def __delitem__(self, port):
        self.pop(port)

    def pop(self, port, *default):
        if port in self:
            self._note_change(port, self[port])
        return super().pop(port, *default)

    def popitem(self):
        port, index = super().popitem()
        self._note_change(port, index)
        return port, index

    def clear(self):
        while self:
            self.popitem()

    def _note_change(self, port, old):
        if self.changes is not None:
            self.changes.setdefault(port, old)

    def give(self, port, index):
        """Record that a port was given an index, even if it doesn't keep it."""
        width = self.given.get(index)
        if index < self.end and width != port.width:
            self.overlaps = True
            if width is None:
                self._inside.add(index)
        self.given[index] = max(width or 0, port.width)
        self.end = max(self.end, index + port.width)

    def place(self, port, index):
        port.global_index = self[port] = index

    def current(self, index):
        """The index that is in use now for one that may have been merged."""
        while index in self._merged:
            index = self._merged[index]
        return index

    def lowest(self, index):
        """The lowest of all indices merged into this one."""
        return self._lowest.get(index, index)

    def merge(self, index1, index2):
        """Turn two indices into one, moving the ports of the smaller group.

        If ports of different widths overlap, an index that is tied to others
        stays: one inside a wider port, or a wide port with others inside. Next
        comes the wider one, as the bits after the other may not be free.
        """
        index1, index2 = self.current(index1), self.current(index2)
        if index1 == index2:
            return
        if self.overlaps:
            def rank(i):
                end = i + self.given[i]
                tied = i in self._inside or (
                    end > i + 1 and any(i < j < end for j in self._inside))
                return not tied, -self.given[i], self.lowest(i)
        else:
            def rank(i): return -len(self._ports[i]), i
        kept, dropped = sorted((index1, index2), key=rank)
        self._merged[dropped] = kept
        self._lowest[kept] = min(self.lowest(kept), self.lowest(dropped))
        for port in self._ports.pop(dropped):
            if self.get(port) == dropped:
                if port.global_index == dropped:
                    port.global_index = kept
                self[port] = kept


class ModuleContext:
    def __init__(self):
        self.instances: List[Any] = []
        self.port_to_global: Dict[Port, int] = {}

    def register_instance(self, instance: Any):
        # Compare identity: distinct gates may be equal, e.g. dataclasses.
        if not any(map(partial(is_, instance), self.instances)):
            self.instances.append(instance)

    def register_submodule(self, submodule: Any):
        """Flatten a sub-module's instances into this context."""
        for instance in submodule._context.instances:
            self.register_instance(instance)

    def reset_indices(self):
        """Reset all global indices before synthesis."""
        for instance in self.instances:
            for port in self.get_circuit_ports(instance):
                port.global_index = None
        self.port_to_global.clear()

    def assign_global_indices(self) -> int:
        """Assigns global indices to all ports in registered instances.

        Ports linked by NoCopyConnection, directly or through other ports and
        in either direction, form one group that shares a single global index.
        Strategies with their own assign_global_index can share indices too.
        """
        ports = [p for inst in self.instances for p in self.get_circuit_ports(inst)]

        shared = defaultdict(list)
        for port in ports:
            for other, strategy in port._connections:
                if self._index_hook(strategy) is NoCopyConnection.assign_global_index:
                    shared[port].append(other)
                    shared[other].append(port)

        placed = _IndexMap()
        placed.update(self.port_to_global)
        self.port_to_global = placed

        port_count = 0
        has_hooks = False
        for port in ports:
            for other, strategy in port._connections:
                if self._index_hook(strategy) not in (
                    NoCopyConnection.assign_global_index,
                    ConnectionStrategy.assign_global_index,
                ):
                    has_hooks = True
                    port_count = self._assign_with_strategy(
                        port, other, strategy, port_count, shared
                    )
            if port not in placed:
                placed.place(port, port_count)
                self._follow_links(port, shared)
                port_count += port.width
        if has_hooks:
            port_count = self._renumber(port_count, shared)
        self.port_to_global = dict(placed)
        return port_count

    @staticmethod
    def _index_hook(strategy):
        return type(strategy).assign_global_index

    def _follow_links(self, port, shared):
        """Make all ports that NoCopyConnection links to a port share its index."""
        placed = self.port_to_global
        group = [port]
        while group:
            member = group.pop()
            for other in shared.get(member, ()):
                if other not in placed:
                    placed.place(other, placed[member])
                    group.append(other)
                elif placed[other] != placed[member]:
                    placed.merge(placed[other], placed[member])

    def _assign_with_strategy(self, port, other, strategy, port_count, shared) -> int:
        """Let a strategy with its own assign_global_index place two ports.

        Ports placed earlier may already share their index with others, so
        they keep it. Returns the next free index.
        """
        placed = self.port_to_global
        ends = (port, other)
        before = [placed.get(p) for p in ends]
        for p, old in zip(ends, before):
            p.global_index = old

        changes = placed.changes = {}
        new_count = strategy.assign_global_index(port, other, port_count, placed)
        placed.changes = None

        def written(p, old):
            """The index the strategy gave a port, as attribute or in the map."""
            return p.global_index if p.global_index != old else placed.get(p, old)

        offered = [written(p, old) for p, old in zip(ends, before)]
        for p in ends:
            changes.pop(p, None)
        unlinked = []

        # Any other ports go where the strategy put them.
        for p, old in changes.items():
            index = placed.current(written(p, old))
            if index is not None:
                placed.place(p, index)
                if index != old:
                    unlinked.append(p)

        share = offered[0] == offered[1]
        for p, old, new in zip(ends, before, offered):
            if new is not None:
                placed.give(p, new)
                # A port that keeps its index brings along the ports that got
                # the same new one.
                if old is not None and (share or new >= port_count):
                    placed.merge(old, new)
        for p, old, new in zip(ends, before, offered):
            index = placed.current(new if old is None else old)
            if index is None:
                placed.pop(p, None)
            else:
                placed.place(p, index)
                if old is None:
                    unlinked.append(p)

        for p in unlinked:
            self._follow_links(p, shared)
        return max(new_count, placed.end)

    def _renumber(self, port_count, shared) -> int:
        """Close the gaps left by indices that were given to a port but that none
        has in the end. Returns the number of indices that remain."""
        placed = self.port_to_global
        for port in list(placed):
            # A strategy may have moved a port without updating the map.
            index = placed.current(port.global_index)
            if index != placed[port]:
                placed.place(port, placed[port] if index is None else index)
                self._follow_links(port, shared)

        # Work on ranges, as a port can be very wide: [order, start, end] each.
        # Ports that overlap are in the same range, and so stay aligned.
        widths: Dict[int, int] = {}
        for port, index in placed.items():
            widths[index] = max(widths.get(index, 0), port.width)
        ranges: List[List[int]] = []
        for start in sorted(widths):
            order, end = placed.lowest(start), start + widths[start]
            if ranges and start < ranges[-1][2]:
                ranges[-1][0] = min(ranges[-1][0], order)
                ranges[-1][2] = max(ranges[-1][2], end)
            else:
                ranges.append([order, start, end])

        # A strategy may count indices that it gives to no port: keep those.
        free = 0
        for start in [*sorted(placed.given), port_count]:
            if free < start:
                ranges.append([free, free, start])
            free = max(free, start + placed.given.get(start, 0))

        new_starts, count = {}, 0
        for _, start, end in sorted(ranges):
            new_starts[start] = count
            count += end - start
        starts = sorted(new_starts)
        for port, index in list(placed.items()):
            start = starts[bisect_right(starts, index) - 1]
            placed.place(port, new_starts[start] + index - start)
        return count

    def get_circuit_ports(self, instance) -> List[Port]:
        return [port for name, port in vars(instance).items() if isinstance(port, Port)]

    def synthesize(self, format: str = "sparse") -> Union[
        Tuple[Dict[int, Dict[int, float]], Dict[int, float]],
        Tuple[np.ndarray, np.ndarray],
    ]:
        """
        Synthesizes global J and h matrices from all registered instances.

        Args:
            format (str): Output format - 'sparse' for adjacency list or 'dense' for numpy matrix

        Returns:
            If format=='sparse':
                Tuple[Dict[int, Dict[int, float]], Dict[int, float]]:
                    - Adjacency list representation of J where J[i][j] is the weight of edge i->j
                    - Dictionary of h biases where h[i] is the bias of node i
            If format=='dense':
                Tuple[np.ndarray, np.ndarray]: Global J coupling matrix and h bias vector
        """
        self.reset_indices()
        total_ports = self.assign_global_indices()

        J_global = {} if format == "sparse" else np.zeros((total_ports, total_ports))
        h_global = {} if format == "sparse" else np.zeros((total_ports, 1))

        self._process_instance_matrices(J_global, h_global, format)
        self._process_connections(J_global, format)

        return J_global, h_global

    def _process_instance_matrices(self, J_global, h_global, format: str):
        """Process internal J and h matrices of instances."""
        for instance in self.instances:
            # Skip module instances that have no J/h (they are port containers only)
            if not hasattr(instance, "J") or not hasattr(instance, "h"):
                continue
            circuit_ports = self.get_circuit_ports(instance)
            for port1 in circuit_ports:
                if port1.global_index is None:
                    continue
                for bit in range(port1.width):
                    gi = port1.global_index + bit
                    local_idx = port1.index + bit
                    if instance.h is not None and local_idx < instance.h.shape[0]:
                        val = float(instance.h.flat[local_idx])
                        if format == "sparse":
                            h_global[gi] = h_global.get(gi, 0.0) + val
                        else:
                            h_global[gi, 0] += val
                    self._add_instance_couplings(
                        instance, local_idx, gi, circuit_ports, J_global, format
                    )

    def _add_instance_couplings(
        self, instance, local_idx, gi, circuit_ports, J_global, format
    ):
        """Add coupling terms from instance J matrix for one source bit."""
        for port2 in circuit_ports:
            if port2.global_index is None:
                continue
            for bit2 in range(port2.width):
                gj = port2.global_index + bit2
                local_idx2 = port2.index + bit2
                if gi == gj:
                    continue
                if (
                    instance.J is None
                    or local_idx >= instance.J.shape[0]
                    or local_idx2 >= instance.J.shape[1]
                ):
                    continue
                weight = instance.J[local_idx, local_idx2]
                if weight != 0:
                    if format == "sparse":
                        _add_coupling_sparse(J_global, gi, gj, weight)
                    else:
                        J_global[gi, gj] += weight

    def _process_connections(self, J_global, format: str):
        """Process connections between instances."""
        connections = {}
        for instance in self.instances:
            for port in self.get_circuit_ports(instance):
                for other_port, strategy in port._connections:
                    pair = (port, other_port)
                    # Both ends may declare the same connection: count it once.
                    key = frozenset(pair) if getattr(strategy, "symmetric", False) else pair
                    connections[key] = (port, other_port, strategy)

        for port, other_port, strategy in connections.values():
            if other_port.global_index is None:
                continue
            if port.global_index == other_port.global_index:
                continue  # one p-bit: a self-coupling has no effect
            for bit in range(port.width):
                strategy.synthesize_connection(
                    port.global_index + bit,
                    other_port.global_index + bit,
                    J_global,
                    format,
                )
