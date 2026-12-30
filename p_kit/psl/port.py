import numpy as np
from typing import Type, Union, TypeVar, Callable, Dict, List, Set, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum
from abc import ABC, abstractmethod


def _add_coupling_sparse(J_global, i, j, weight):
    row = J_global.setdefault(i, {})
    row[j] = row.get(j, 0.0) + float(weight)


class ConnectionStrategy(ABC):
    """Base strategy for port connections in quantum circuits."""

    @abstractmethod
    def synthesize_connection_sparse(
        self, source_idx: int, target_idx: int, J_global: Dict[int, Dict[int, float]]
    ) -> None:
        """Add connection weights to global J matrix during synthesis (sparse format)."""
        pass

    @abstractmethod
    def synthesize_connection_dense(
        self, source_idx: int, target_idx: int, J_global: np.ndarray
    ) -> None:
        """Add connection weights to global J matrix during synthesis (dense format)."""
        pass

    def synthesize_connection(
        self,
        source_idx: int,
        target_idx: int,
        J_global: Union[Dict[int, Dict[int, float]], np.ndarray],
        format: str = "sparse",
    ) -> None:
        """Dispatch to appropriate synthesis method based on format."""
        if format == "sparse":
            self.synthesize_connection_sparse(source_idx, target_idx, J_global)
        else:
            self.synthesize_connection_dense(source_idx, target_idx, J_global)


class NoCopyConnection(ConnectionStrategy):
    """Direct connection between ports with shared global index."""

    def synthesize_connection_sparse(
        self, source_idx: int, target_idx: int, J_global: Dict[int, Dict[int, float]]
    ) -> None:
        # No weights added for NO_COPY - they share a global index
        pass

    def synthesize_connection_dense(
        self, source_idx: int, target_idx: int, J_global: np.ndarray
    ) -> None:
        # No weights added for NO_COPY - they share a global index
        pass

    def synthesize_connection(self, source_idx, target_idx, J_global, format="sparse"):
        return super().synthesize_connection(source_idx, target_idx, J_global, format)


class VanillaCopyConnection(ConnectionStrategy):
    """Standard copy connection with weight 1.0."""

    def synthesize_connection_sparse(
        self, source_idx: int, target_idx: int, J_global: Dict[int, Dict[int, float]]
    ) -> None:
        _add_coupling_sparse(J_global, source_idx, target_idx, 1.0)
        _add_coupling_sparse(J_global, target_idx, source_idx, 1.0)

    def synthesize_connection_dense(
        self, source_idx: int, target_idx: int, J_global: np.ndarray
    ) -> None:
        J_global[source_idx, target_idx] += 1.0
        J_global[target_idx, source_idx] += 1.0

    def synthesize_connection(self, source_idx, target_idx, J_global, format="sparse"):
        return super().synthesize_connection(source_idx, target_idx, J_global, format)


class WeightedCopyConnection(ConnectionStrategy):
    """Copy connection with customizable weight."""

    def __init__(self, weight: float):
        self.weight = weight

    def synthesize_connection_sparse(
        self, source_idx: int, target_idx: int, J_global: Dict[int, Dict[int, float]]
    ) -> None:
        _add_coupling_sparse(J_global, source_idx, target_idx, self.weight)
        _add_coupling_sparse(J_global, target_idx, source_idx, self.weight)

    def synthesize_connection_dense(
        self, source_idx: int, target_idx: int, J_global: np.ndarray
    ) -> None:
        J_global[source_idx, target_idx] += self.weight
        J_global[target_idx, source_idx] += self.weight

    def synthesize_connection(self, source_idx, target_idx, J_global, format="sparse"):
        return super().synthesize_connection(source_idx, target_idx, J_global, format)


@dataclass
class Port:
    """
    Represents a port in a quantum circuit that can be connected to other ports.

    The Port class handles connections between different components of quantum circuits,
    managing both local and global indices for matrix operations.

    Attributes:
        name (str): Name identifier for the port
        circuit (Any): Reference to the parent circuit
        index (int): Local index within the parent circuit
        global_index (int): Global index in the synthesized system
        _connections (List): (port, strategy) pairs, one per connected port

    Example:
        >>> port1 = Port("input1")
        >>> port2 = Port("output1")
        >>> port1.connect(port2, ConnectionType.NO_COPY)
    """

    name: str
    circuit: Any = None
    index: int = None
    global_index: int = None
    width: int = 1
    # Not a dict keyed by port: copying or unpickling a cycle of connections would
    # hash a port before its attributes are restored.
    _connections: List = field(default_factory=list)

    @property
    def global_indices(self) -> List[int]:
        """Returns all global indices covered by this port (one per bit)."""
        if self.global_index is None:
            return []
        return list(range(self.global_index, self.global_index + self.width))

    def __hash__(self):
        """
        Generates a hash based on the combination of circuit reference and port name.

        Returns:
            int: Hash value for the port
        """
        return hash((id(self.circuit), self.name))

    def __eq__(self, other):
        """
        Compares two ports for equality based on circuit reference and name.

        Args:
            other (Port): Another port to compare with

        Returns:
            bool: True if ports are equal, False otherwise
        """
        if not isinstance(other, Port):
            return False
        return id(self.circuit) == id(other.circuit) and self.name == other.name

    def connect(self, other_port: "Port", strategy: ConnectionStrategy):
        """
        Establishes a connection between this port and another port.

        A port can be connected to several others. Connecting it again to the
        same port replaces the earlier connection.

        Args:
            other_port (Port): Target port to connect to
            strategy: Connection strategy defining the connection behavior
        """
        if self.circuit is None or other_port.circuit is None:
            raise ValueError("Both ports must be bound to circuits")
        if self.index is None or other_port.index is None:
            raise ValueError("Both ports must have assigned indices")
        if self.width != other_port.width:
            raise ValueError(
                f"Cannot connect ports of different widths: {self.width} vs {other_port.width}"
            )

        if isinstance(strategy, type):
            strategy = strategy()

        self._connections = [
            (port, s) for port, s in self._connections if port != other_port
        ] + [(other_port, strategy)]
        self._connection_strategy = strategy
        self._connected_port = other_port
