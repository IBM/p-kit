from .port import *
from .port import _add_coupling_sparse
from collections import defaultdict
from typing import Dict, List, Tuple, Union, Any
import numpy as np


class ModuleContext:
    def __init__(self):
        self.instances: List[Any] = []
        self.port_to_global: Dict[Port, int] = {}

    def register_instance(self, instance: Any):
        # Compare identity: distinct gates may be equal, e.g. dataclasses.
        if all(existing is not instance for existing in self.instances):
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

        port_count = 0
        for port in ports:
            for other, strategy in port._connections:
                if self._index_hook(strategy) not in (
                    NoCopyConnection.assign_global_index,
                    ConnectionStrategy.assign_global_index,
                ):
                    port_count = self._assign_with_strategy(
                        port, other, strategy, port_count, shared
                    )
            if port not in self.port_to_global:
                self._set_group_index(port, port_count, shared)
                port_count += port.width
        return port_count

    @staticmethod
    def _index_hook(strategy):
        return type(strategy).assign_global_index

    def _set_group_index(self, port, index, shared):
        """Give an index to a port and all ports NoCopyConnection links to it."""
        group, seen = [port], set()
        while group:
            member = group.pop()
            if member in seen:
                continue
            seen.add(member)
            member.global_index = index
            self.port_to_global[member] = index
            group.extend(shared[member])

    def _assign_with_strategy(self, port, other, strategy, port_count, shared) -> int:
        """Let a strategy with its own assign_global_index place two ports.

        Ports placed earlier may already share their index with others, so
        they keep it. Returns the next free index.
        """
        placed = self.port_to_global
        before = {p: placed.get(p) for p in (port, other)}
        for p, index in before.items():
            p.global_index = index
        new_count = strategy.assign_global_index(port, other, port_count, placed)
        after = {p: p.global_index for p in before}

        known = sorted({index for index in before.values() if index is not None})
        if known and after[port] is not None and after[port] == after[other]:
            after = dict.fromkeys(after, known[0])  # join the port placed first
            new_count = port_count
        else:
            for p, index in before.items():
                if index is not None:
                    after[p] = index
            if after == before:
                new_count = port_count

        for p, index in after.items():
            if index is None:
                placed.pop(p, None)
        # Only now: numbering one port's group may place the other port too.
        for p, index in after.items():
            if index is not None:
                self._set_group_index(p, index, shared)

        if len(known) == 2 and after[port] == after[other]:
            # Both had an index: merge the second into the first, close the gap.
            for p, index in placed.items():
                if index == known[1]:
                    p.global_index = placed[p] = known[0]
                elif index > known[1]:
                    p.global_index = placed[p] = index - port.width
            new_count -= port.width
        return new_count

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
