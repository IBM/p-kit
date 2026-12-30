from .port import *
from .port import _add_coupling_sparse
from bisect import bisect_left
from collections import defaultdict
from functools import partial
from operator import is_
from typing import Dict, List, Tuple, Union, Any
import numpy as np


class _IndexMap(dict):
    """Global index of each port, remembering every index a port was given."""

    def __init__(self, *args):
        super().__init__(*args)
        self.given: Dict[int, int] = {}  # index -> width

    def __setitem__(self, port, index):
        self.given.setdefault(index, port.width)
        super().__setitem__(port, index)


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

        # Merged indices point to the one that replaces them. Merging ports and
        # closing gaps is left to the end: doing it for each connection would be
        # slow, and would pull indices from under ports that a strategy placed
        # besides its two ends.
        merged: Dict[int, int] = {}
        self.port_to_global = _IndexMap(self.port_to_global)

        port_count = 0
        for port in ports:
            for other, strategy in port._connections:
                if self._index_hook(strategy) not in (
                    NoCopyConnection.assign_global_index,
                    ConnectionStrategy.assign_global_index,
                ):
                    port_count = self._assign_with_strategy(
                        port, other, strategy, port_count, shared, merged
                    )
            if port not in self.port_to_global:
                self._place(port, port_count, shared)
                port_count += port.width
        port_count = self._renumber(port_count, shared, merged)
        self.port_to_global = dict(self.port_to_global)
        return port_count

    @staticmethod
    def _index_hook(strategy):
        return type(strategy).assign_global_index

    def _place(self, port, index, shared):
        """Give an index to a port, and to all ports NoCopyConnection links to
        it that have none yet."""
        port.global_index = self.port_to_global[port] = index
        group = list(shared[port])
        while group:
            member = group.pop()
            if member not in self.port_to_global:
                member.global_index = self.port_to_global[member] = index
                group.extend(shared[member])

    @staticmethod
    def _current(index, merged):
        """Follow merges to the index that is in use now."""
        while index in merged:
            if merged[index] in merged:  # shorten the path for the next lookup
                merged[index] = merged[merged[index]]
            index = merged[index]
        return index

    def _merge(self, index1, index2, merged):
        """Turn two indices into one, the lower of them."""
        low, high = sorted(self._current(i, merged) for i in (index1, index2))
        if low != high:
            merged[high] = low

    def _assign_with_strategy(
        self, port, other, strategy, port_count, shared, merged
    ) -> int:
        """Let a strategy with its own assign_global_index place two ports.

        Ports placed earlier may already share their index with others, so
        they keep it. Returns the next free index.
        """
        placed = self.port_to_global
        ends = (port, other)
        before = [self._current(placed.get(p), merged) for p in ends]
        for p, index in zip(ends, before):
            p.global_index = index
            if index is not None:
                placed[p] = index
        new_count = strategy.assign_global_index(port, other, port_count, placed)
        offered = [p.global_index for p in ends]
        share = offered[0] == offered[1]

        for p, old, new in zip(ends, before, offered):
            if new is not None:
                placed.given.setdefault(new, p.width)
                # A port that keeps its index brings along the ports that got
                # the same new one.
                if old is not None and (share or new >= port_count):
                    self._merge(old, new, merged)
            if old is None:
                placed.pop(p, None)
        for p, old, new in zip(ends, before, offered):
            if old is not None:
                p.global_index = placed[p] = self._current(old, merged)
            elif new is not None:
                self._place(p, self._current(new, merged), shared)
        return new_count

    def _renumber(self, port_count, shared, merged) -> int:
        """Apply the merges, and close the gaps left by indices that were given
        to a port but that none has in the end. Returns the number of p-bits."""
        placed = self.port_to_global
        for port, index in placed.items():
            # Strategies may place other ports too: like synthesis, go by the
            # port's own attribute.
            if port.global_index is None:
                port.global_index = index
            placed.given.setdefault(port.global_index, port.width)
        for port, others in shared.items():
            for other in others:
                self._merge(port.global_index, other.global_index, merged)

        for port in placed:
            port.global_index = self._current(port.global_index, merged)
        used = {bit for port in placed for bit in port.global_indices}
        gaps = sorted(
            {i + bit for i, width in placed.given.items() for bit in range(width)
             if i + bit < port_count} - used
        )
        for port in placed:
            port.global_index -= bisect_left(gaps, port.global_index)
            placed[port] = port.global_index
        return port_count - len(gaps)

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
