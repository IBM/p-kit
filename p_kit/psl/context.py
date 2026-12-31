from .port import *
from .port import _add_coupling_sparse, _index_writes
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import MutableMapping
from contextlib import contextmanager
from functools import partial
from operator import is_
from typing import Dict, List, Tuple, Union, Any
import numpy as np


class _Region:
    """Consecutive indices held by ports that overlap, and so only move together."""

    __slots__ = ("start", "end", "order", "ports", "spans", "shift")

    def __init__(self, start, end, order):
        self.start, self.end = start, end
        self.order = order  # regions are finally numbered in this order
        self.ports: Dict[Port, None] = {}  # none are left once they have moved
        # The first index of a port and the one after its last -> number of ports.
        self.spans: Dict[Tuple[int, int], int] = defaultdict(int)
        self.shift = 0  # how far the ports moved

    def add(self, port, index):
        self.ports[port] = None
        self.spans[index, index + port.width] += 1

    def absorb(self, other, shift=0):
        """Take over the ports of another region, which move by some distance."""
        self.ports.update(other.ports)
        for (start, end), count in other.spans.items():
            self.spans[start + shift, end + shift] += count
        self.order = min(self.order, other.order)


class _IndexMap(dict):
    """Global index of each port while indices are being assigned.

    Strategies write to this map and to the ports, so every kind of write is
    tracked. Once a strategy is done, lift(), place() and merge() settle the
    ports in regions. That way, ports that overlap stay aligned, and there is no
    need to go through all ports for each connection.
    """

    # dict's own versions of these would bypass __setitem__.
    update = MutableMapping.update
    setdefault = MutableMapping.setdefault

    def __init__(self, circuit_ports=()):
        super().__init__()
        # The ports themselves, as a copy of a port is equal to it.
        self._originals: Dict[Port, Port] = {}
        for port in circuit_ports:
            self._originals.setdefault(port, port)
        # Every index given to a port -> width of the widest one.
        self.given: Dict[int, int] = {}
        self.end = 0  # the next free index
        self.changes = None  # ports a strategy changes -> their index before
        self.attributes = {}  # ports -> the global_index a strategy sets
        # While a strategy synthesizes another circuit: ports that are also in
        # there -> their global_index before.
        self.outer_indices = None
        # Disjoint regions in increasing order, including those that have moved.
        self._regions: List[_Region] = []
        self._starts: List[int] = []

    def __ior__(self, other):
        self.update(other)
        return self

    def __setitem__(self, port, index):
        if index == self.get(port):
            return
        port = self._originals.setdefault(port, port)
        self._note_change(port)
        self.give(port, index)
        super().__setitem__(port, index)

    def __delitem__(self, port):
        self.pop(port)

    def pop(self, port, *default):
        if port in self:
            self._note_change(port)
        return super().pop(port, *default)

    def popitem(self):
        if self:
            self._note_change(next(reversed(self)))
        return super().popitem()

    def clear(self):
        while self:
            self.popitem()

    def _note_change(self, port):
        if self.changes is not None:
            self.changes.setdefault(self.original(port), self.get(port))

    def original(self, port):
        """The port of this circuit that a port is a copy of, or else itself."""
        return self._originals.get(port, port)

    def note_attribute(self, port, index):
        """Track that a strategy is about to set the global_index of a port,
        unless the port is a copy or belongs to another circuit."""
        if self._originals.get(port) is not port:
            return
        if self.outer_indices is not None:
            self.outer_indices.setdefault(port, port.global_index)
        else:
            self._note_change(port)
            self.attributes[port] = index
            if index is not None:
                self.give(port, index)

    def give(self, port, index):
        """Record that a port was given an index, even if it doesn't keep it."""
        self.given[index] = max(self.given.get(index, 0), port.width)
        self.end = max(self.end, index + port.width)

    def _region_at(self, index):
        at = bisect_right(self._starts, index) - 1
        if at >= 0 and index < self._regions[at].end:
            return self._regions[at]
        return None

    def trace(self, index):
        """Where an index is now, if the ports that had it have moved."""
        region = self._region_at(index)
        while region is not None and not region.ports:
            index += region.shift
            region = self._region_at(index)
        return index

    def lift(self, ports):
        """Take ports out of their regions, before they are placed elsewhere."""
        changed = {}
        for port in ports:
            start, end = self[port], self[port] + port.width
            region = self._region_at(start)
            del region.ports[port]
            region.spans[start, end] -= 1
            if not region.spans[start, end]:
                del region.spans[start, end]
                # A single bit doesn't hold any other ports together.
                if end - start > 1 or not region.ports:
                    changed[region.start] = region
        for region in changed.values():
            self._split(region)

    def _split(self, region):
        """Replace a region that ports have left by one for each group of ports
        that still overlap."""
        at = bisect_left(self._starts, region.start)
        parts: List[_Region] = []
        for start, end in sorted(region.spans):
            if not parts or start >= parts[-1].end:
                parts.append(_Region(start, end, region.order + start - region.start))
            parts[-1].end = max(parts[-1].end, end)
        starts = [part.start for part in parts]
        if len(parts) == 1:  # only the ends can differ
            part = parts[0]
            region.start, region.end, region.order = part.start, part.end, part.order
            parts = [region]
        else:
            for port in region.ports:
                parts[bisect_right(starts, self[port]) - 1].add(port, self[port])
        self._regions[at:at + 1] = parts
        self._starts[at:at + 1] = starts

    def place(self, port, index):
        """Settle a port at an index, where it may overlap other ports."""
        port.global_index = self[port] = index
        end = index + port.width
        region = self._region_at(index)
        if region is None or end > region.end or not region.ports:
            region = self._cover(index, end)
        region.add(port, index)

    def _cover(self, start, end) -> _Region:
        """Make a single region of a range and of all regions it overlaps."""
        first = bisect_right(self._starts, start) - 1
        if first < 0 or self._regions[first].end <= start:
            first += 1
        last = bisect_left(self._starts, end)
        parts = [part for part in self._regions[first:last] if part.ports]
        if parts:
            region = max(parts, key=lambda part: len(part.ports))
            for part in parts:
                if part is not region:
                    region.absorb(part)
            region.start = min(start, parts[0].start)
            region.end = max(end, parts[-1].end)
            region.order = min(start, region.order)
        else:
            region = _Region(start, end, start)
        self._regions[first:last] = [region]
        self._starts[first:last] = [region.start]
        return region

    def port_near(self, index, port):
        """A port that keeps its distance to an index, if the index is held by
        another port than the given one."""
        region = self._region_at(index)
        if region is None or not region.ports:
            return None
        if port in region.ports and not any(
            other is not port and 0 <= index - self[other] < other.width
            for other in region.ports
        ):
            return None
        return next(iter(region.ports))

    def merge(self, index1, index2):
        """Turn two indices into one, by moving a region with all its ports."""
        if index1 == index2:
            return
        region1, region2 = self._region_at(index1), self._region_at(index2)
        if region1 is region2:
            raise ValueError(
                "Cannot give two ports the same index: "
                "they are connected to different bits of the same port"
            )
        shift = index1 - index2  # from region2 to region1
        fits1 = region1.start <= region2.start + shift and region2.end + shift <= region1.end
        fits2 = region2.start <= region1.start - shift and region1.end - shift <= region2.end
        if fits1 and fits2:  # move the smaller group, or else the later one
            fits1 = (-len(region1.ports), region1.start) < (-len(region2.ports), region2.start)
        if fits1:
            self._move(region2, region1, shift)
        elif fits2:
            self._move(region1, region2, -shift)
        else:
            start = min(region1.start, region2.start + shift)
            width = max(region1.end, region2.end + shift) - start
            region = _Region(self.end, self.end + width, region1.order)
            self._regions.append(region)
            self._starts.append(region.start)
            self.given[region.start] = width
            self.end = region.end
            self._move(region1, region, region.start - start)
            self._move(region2, region, region.start - start + shift)

    def _move(self, region, into, shift):
        """Move all ports of a region into another one."""
        for port in region.ports:
            index = self[port] + shift
            port.global_index = index
            super().__setitem__(port, index)
        into.absorb(region, shift)
        region.shift = shift
        region.ports = {}
        region.spans.clear()

    def renumber(self) -> int:
        """Close the gaps left by indices that were given to a port but that none
        has in the end. Returns the number of indices that remain."""
        ranges = [(region.order, region.start, region.end, region.ports)
                  for region in self._regions if region.ports]

        # A strategy may count indices that it gives to no port: keep those.
        free = 0
        for start in [*sorted(self.given), self.end]:
            if free < start:
                ranges.append((free, free, start, ()))
            free = max(free, start + self.given.get(start, 0))

        count = 0
        for _, start, end, ports in sorted(ranges):  # no two starts are equal
            for port in ports:
                port.global_index = count + self[port] - start
            count += end - start
        return count


class _AssignedIndices:
    """Tracks the ports of a circuit once their indices are final, while its
    strategies add couplings."""

    def __init__(self, ports):
        self._ports = set(map(id, ports))  # not their copies, which are equal
        self.outer_indices = None  # as in _IndexMap

    def note_attribute(self, port, index):
        if self.outer_indices is not None and id(port) in self._ports:
            self.outer_indices.setdefault(port, port.global_index)


@contextmanager
def _notifying(tracker):
    """Notify a tracker of each global_index that is set, while strategies run."""
    trackers = _index_writes.trackers
    _index_writes.trackers = (*trackers, tracker)
    try:
        yield
    finally:
        _index_writes.trackers = trackers


@contextmanager
def _keeping_outer_indices():
    """If a strategy works with another circuit, let the ports that are in both
    circuits have their own indices back afterwards."""
    outer = _index_writes.trackers[-1] if _index_writes.trackers else None
    if outer is None or outer.outer_indices is not None:
        yield
        return
    outer.outer_indices = {}
    try:
        yield
    finally:
        for port, index in outer.outer_indices.items():
            port.global_index = index
        outer.outer_indices = None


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

    @_keeping_outer_indices()
    def reset_indices(self):
        """Reset all global indices before synthesis."""
        for port in self.port_to_global:  # some may be in no registered instance
            port.global_index = None
        for instance in self.instances:
            for port in self.get_circuit_ports(instance):
                port.global_index = None
        self.port_to_global.clear()

    @_keeping_outer_indices()
    def assign_global_indices(self) -> int:
        """Assigns global indices to all ports in registered instances, afresh.

        Ports linked by NoCopyConnection, directly or through other ports and
        in either direction, form one group that shares a single global index.
        Strategies with their own assign_global_index can share indices too.
        """
        self.reset_indices()
        ports = [p for inst in self.instances for p in self.get_circuit_ports(inst)]

        connected = [other for port in ports for other, _ in port._connections]
        placed = self.port_to_global = _IndexMap(ports + connected)

        shared = defaultdict(list)
        for port in ports:
            for other, strategy in port._connections:
                if self._index_hook(strategy) is NoCopyConnection.assign_global_index:
                    other = placed.original(other)
                    shared[port].append(other)
                    shared[other].append(port)

        has_hooks = False
        for port in ports:
            for other, strategy in port._connections:
                if self._index_hook(strategy) not in (
                    NoCopyConnection.assign_global_index,
                    ConnectionStrategy.assign_global_index,
                ):
                    has_hooks = True
                    self._assign_with_strategy(port, other, strategy, shared)
            if port not in placed:
                placed.place(port, placed.end)
                self._follow_links(port, shared)
        port_count = placed.renumber() if has_hooks else placed.end
        self.port_to_global = {port: port.global_index for port in placed}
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

    def _assign_with_strategy(self, port, other, strategy, shared):
        """Let a strategy with its own assign_global_index place two ports.

        Ports placed earlier may already share their index with others, so
        they stay with those.
        """
        placed = self.port_to_global
        ends = port, other = placed.original(port), placed.original(other)
        before = [placed.get(p) for p in ends]
        for p, old in zip(ends, before):
            p.global_index = old

        changes, attributes = placed.changes, placed.attributes = {}, {}
        with _notifying(placed):
            port_count = strategy.assign_global_index(port, other, placed.end, placed)
        placed.changes = None
        placed.end = max(placed.end, port_count)

        def written(p, old):
            """The index the strategy gave a port, as attribute or in the map."""
            new = attributes.get(p)
            return placed.get(p, old) if new in (None, old) else new

        given = [written(p, old) for p, old in zip(ends, before)]
        moves, lifted, to_merge = {}, [], []
        for p, old, new in zip(ends, before, given):
            changes.pop(p, None)
            if new is not None:
                new = placed.trace(new)
            if old is not None:
                p.global_index = placed[p] = old
                if new not in (None, old):
                    to_merge.append((p, new))
            elif new is not None:
                moves[p] = new
            else:
                placed.pop(p, None)

        # Any other ports go where the strategy put them.
        for p, old in changes.items():
            new = written(p, old)
            if new is not None:
                new = placed.trace(new)
            if old is not None:
                p.global_index = placed[p] = old  # until it is placed again
            if new not in (None, old):
                moves[p] = new
                if old is not None:
                    lifted.append(p)

        placed.lift(lifted)
        for p, new in moves.items():
            placed.place(p, new)

        # Ports that already had an index bring along those that got the same
        # new one, if there are any. Look for them before anything is merged.
        near = [(p, new, placed.port_near(new, p)) for p, new in to_merge]
        near = [(p, q, new - placed[q]) for p, new, q in near if q is not None]
        for p, q, distance in near:
            placed.merge(placed[p], placed[q] + distance)
        if given[0] is not None and given[0] == given[1]:
            placed.merge(placed[port], placed[other])
        for p in moves:
            self._follow_links(p, shared)

    def get_circuit_ports(self, instance) -> List[Port]:
        return [port for name, port in vars(instance).items() if isinstance(port, Port)]

    @_keeping_outer_indices()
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
        total_ports = self.assign_global_indices()

        J_global = {} if format == "sparse" else np.zeros((total_ports, total_ports))
        h_global = {} if format == "sparse" else np.zeros((total_ports, 1))

        with _notifying(_AssignedIndices(self.port_to_global)):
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
            start, other_start = map(self.port_to_global.get, (port, other_port))
            if other_start is None:
                continue
            if start == other_start:
                continue  # one p-bit: a self-coupling has no effect
            for bit in range(port.width):
                strategy.synthesize_connection(
                    start + bit,
                    other_start + bit,
                    J_global,
                    format,
                )
