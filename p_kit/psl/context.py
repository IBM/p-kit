from .port import *
from .port import _add_coupling_sparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import MutableMapping
from functools import partial
from operator import is_
from typing import Dict, List, Tuple, Union, Any
import numpy as np


class _Region:
    """Consecutive indices held by ports that overlap, and so only move together."""

    __slots__ = ("start", "end", "order", "ports", "uniform", "shift")

    def __init__(self, start, end, order):
        self.start, self.end = start, end
        self.order = order  # regions are finally numbered in this order
        self.ports: List[Port] = []  # some may have left
        self.uniform = True  # whether each port spans the whole region
        self.shift = 0  # how far the ports went, once they have moved


class _IndexMap(dict):
    """Global index of each port while indices are being assigned.

    Strategies write to this map too, so every kind of write is tracked. Once a
    strategy is done, place() and merge() settle the ports in regions. That way,
    ports that overlap stay aligned, and there is no need to go through all
    ports for each connection.
    """

    # dict's own versions of these would bypass __setitem__.
    update = MutableMapping.update
    setdefault = MutableMapping.setdefault

    def __init__(self):
        super().__init__()
        # Every index given to a port -> width of the widest one.
        self.given: Dict[int, int] = {}
        self.end = 0  # the next free index
        self.changes = None  # ports a strategy changes -> their index before
        # Disjoint regions in increasing order, including those that were left.
        self._regions: List[_Region] = []
        self._starts: List[int] = []

    def __ior__(self, other):
        self.update(other)
        return self

    def __setitem__(self, port, index):
        old = self.get(port)
        if index == old:
            return
        self._note_change(port, old)
        self.give(port, index)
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
        self.given[index] = max(self.given.get(index, 0), port.width)
        self.end = max(self.end, index + port.width)

    def locate(self, index):
        """The region that holds an index now, if any, and the index itself,
        which is another one if its ports have moved."""
        while True:
            at = bisect_right(self._starts, index) - 1
            if at < 0 or index >= self._regions[at].end:
                return None, index
            region = self._regions[at]
            if not region.shift:
                return region, index
            index += region.shift

    def place(self, port, index):
        """Settle a port at an index, where it may overlap other ports."""
        region, index = self.locate(index)
        port.global_index = self[port] = index
        end = index + port.width
        if region is None or end > region.end or not self._holds_ports(region):
            region = self._cover(index, end)
        if (region.start, region.end) != (index, end):
            region.uniform = False
        region.ports.append(port)

    def _cover(self, start, end) -> _Region:
        """Make a single region of a range and of all regions it overlaps."""
        first = bisect_right(self._starts, start) - 1
        if first < 0 or self._regions[first].end <= start:
            first += 1
        last = bisect_left(self._starts, end)
        parts = [part for part in self._regions[first:last] if self._holds_ports(part)]
        if parts:
            region = max(parts, key=lambda part: len(part.ports))
            region.ports += [port for part in parts if part is not region
                             for port in self._ports_in(part)]
            region.start = min([start, *(part.start for part in parts)])
            region.end = max([end, *(part.end for part in parts)])
            region.order = min([start, *(part.order for part in parts)])
            region.uniform = False
        else:
            region = _Region(start, end, start)
        self._regions[first:last] = [region]
        self._starts[first:last] = [region.start]
        return region

    def _holds_ports(self, region) -> bool:
        return any(region.start <= self.get(port, -1) < region.end
                   for port in region.ports)

    def _ports_in(self, region) -> List[Port]:
        """The ports that are still in a region."""
        return [port for port in dict.fromkeys(region.ports)
                if region.start <= self.get(port, -1) < region.end]

    def leave(self, index):
        """Update the region at an index that a port has left: those it leaves
        behind may not overlap without it."""
        region, _ = self.locate(index)
        if region is None or region.uniform:
            return
        parts: List[_Region] = []
        for port in sorted(self._ports_in(region), key=self.get):
            start, end = self[port], self[port] + port.width
            if not parts or start >= parts[-1].end:
                parts.append(_Region(start, end, region.order + start - region.start))
            part = parts[-1]
            if (part.start, part.end) != (start, end):
                part.uniform = False
                part.end = max(part.end, end)
            part.ports.append(port)
        at = bisect_left(self._starts, region.start)
        self._regions[at:at + 1] = parts
        self._starts[at:at + 1] = [part.start for part in parts]

    def merge(self, index1, index2):
        """Turn two indices into one, by moving a region with all its ports."""
        (region1, index1), (region2, index2) = map(self.locate, (index1, index2))
        if index1 == index2:
            return
        for region in (region1, region2):
            if region is None or not self._holds_ports(region):
                return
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
        for port in self._ports_in(region):
            index = self[port]
            if port.global_index == index:
                port.global_index += shift
            super().__setitem__(port, index + shift)
            into.ports.append(port)
        into.order = min(into.order, region.order)
        if not region.uniform or region.end - region.start != into.end - into.start:
            into.uniform = False
        region.shift = shift
        region.ports = []

    def renumber(self) -> int:
        """Close the gaps left by indices that were given to a port but that none
        has in the end. Returns the number of indices that remain."""
        used = {self.locate(index)[0] for index in set(self.values())}
        ranges = [(region.order, region.start, region.end) for region in used]

        # A strategy may count indices that it gives to no port: keep those.
        free = 0
        for start in [*sorted(self.given), self.end]:
            if free < start:
                ranges.append((free, free, start))
            free = max(free, start + self.given.get(start, 0))

        new_starts, count = {}, 0
        for _, start, end in sorted(ranges):
            new_starts[start] = count
            count += end - start
        starts = sorted(new_starts)
        for port, index in self.items():
            start = starts[bisect_right(starts, index) - 1]
            port.global_index = new_starts[start] + index - start
        return count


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
        port_count = self._renumber(shared) if has_hooks else placed.end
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
        ends = (port, other)
        before = [placed.get(p) for p in ends]
        for p, old in zip(ends, before):
            p.global_index = old

        changes = placed.changes = {}
        port_count = strategy.assign_global_index(port, other, placed.end, placed)
        placed.changes = None
        placed.end = max(placed.end, port_count)

        def written(p, old):
            """The index the strategy gave a port, as attribute or in the map."""
            return p.global_index if p.global_index != old else placed.get(p, old)

        given = [written(p, old) for p, old in zip(ends, before)]
        to_place, to_merge = [], []
        for p, old, new in zip(ends, before, given):
            changes.pop(p, None)
            if new is not None:
                placed.give(p, new)
            if old is not None:
                p.global_index = placed[p] = old
                to_merge.append((p, new))
            elif new is not None:
                to_place.append((p, new))
            else:
                placed.pop(p, None)

        # Any other ports go where the strategy put them.
        left = []
        for p, old in changes.items():
            new = written(p, old)
            if new is None or new == old:
                if old is not None:
                    p.global_index = placed[p] = old
                continue
            to_place.append((p, new))
            if old is not None:
                left.append(old)
        for index in left:
            placed.leave(index)

        for p, new in to_place:
            placed.place(p, new)
        # Ports that already had an index bring along those that got the same
        # new one, if there are any.
        for p, new in to_merge:
            if new is not None:
                placed.merge(placed[p], new)
        if given[0] is not None and given[0] == given[1]:
            placed.merge(placed[port], placed[other])
        for p, _ in to_place:
            self._follow_links(p, shared)

    def _renumber(self, shared) -> int:
        placed = self.port_to_global
        for port in list(placed):
            # A strategy may have moved a port without updating the map.
            old, new = placed[port], port.global_index
            if new is None or placed.locate(new)[1] == old:
                port.global_index = old
            else:
                placed[port] = new
                placed.leave(old)
                placed.place(port, new)
                self._follow_links(port, shared)
        return placed.renumber()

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
