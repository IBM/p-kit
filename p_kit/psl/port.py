import threading
import numpy as np
from typing import Type, Union, TypeVar, Callable, Dict, List, Set, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum
from abc import ABC, abstractmethod


class _IndexWrites(threading.local):
    # What to notify of each global_index that is set in this thread: one tracker
    # per circuit whose strategies are running. A strategy can synthesize another
    # circuit, which has its own strategies. The innermost circuit comes last.
    trackers = ()


_index_writes = _IndexWrites()


def _add_coupling_sparse(J_global, i, j, weight):
    row = J_global.setdefault(i, {})
    row[j] = row.get(j, 0.0) + float(weight)


class ConnectionStrategy(ABC):
    """Base strategy for port connections in quantum circuits."""

    # Whether synthesizing a connection from one end already couples both
    # directions. Declaring it from the other end too then adds nothing.
    symmetric = False

    def assign_global_index(
        self,
        source_port: "Port",
        target_port: "Port",
        port_count: int,
        port_to_global: Dict["Port", int],
    ) -> int:
        """Assign a global index to the source port, and optionally the target.

        By default only the source port is assigned. Override this to let the
        ports share an index, by giving both the same ``global_index``.

        Args:
            source_port (Port): Port that declares the connection
            target_port (Port): Port it is connected to
            port_count (int): Next free global index
            port_to_global (Dict): Index of every port assigned so far, which
                can include either of the two

        Returns:
            int: Next free global index after this call

        A port that already has an index stays with the ports that share it. If
        it is given the index of another port, their indices are merged, and
        otherwise a new index is ignored. Other ports of the same module can be
        placed or moved too, by setting their ``global_index`` or their entry in
        ``port_to_global``. They then share each index on which they overlap
        another port.

        A strategy may also synthesize another module. Ports that are part of
        both keep the index that they have here.

        Ports of different widths may overlap, e.g. a one-bit port on some bit
        of a wider one, and then stay aligned. As the bits of a port always have
        consecutive indices, two wide ports that share one bit also share those
        next to it. Synthesis raises ValueError if two bits of the same port
        would have to share an index.

        Indices are provisional: they change when others are merged, and once
        all ports are placed, they are renumbered to close the gaps left by
        indices that no port kept.
        """
        source_port.global_index = port_count
        port_to_global[source_port] = port_count
        return port_count + source_port.width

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
        """Dispatch to appropriate synthesis method based on format.

        A strategy may also synthesize another module here, just as in
        assign_global_index.
        """
        if format == "sparse":
            self.synthesize_connection_sparse(source_idx, target_idx, J_global)
        else:
            self.synthesize_connection_dense(source_idx, target_idx, J_global)


class NoCopyConnection(ConnectionStrategy):
    """Direct connection between ports with shared global index."""

    symmetric = True

    def assign_global_index(self, source_port, target_port, port_count, port_to_global):
        source_port.global_index = port_count
        target_port.global_index = port_count
        port_to_global[source_port] = port_count
        port_to_global[target_port] = port_count
        return port_count + source_port.width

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

    symmetric = True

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

    symmetric = True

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
        name (str): Name identifier for the port, which others may have too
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

    def __setattr__(self, name, value):
        if name == "global_index":
            for tracker in _index_writes.trackers:
                tracker.note_attribute(self, value)
        super().__setattr__(name, value)

    def __setstate__(self, state):
        """Restore a copied or pickled port.

        Ports pickled before `_connections` became a list hold their only
        connection in `_connected_port` and `_connection_strategy`.
        """
        self.__dict__.update(state)
        if not isinstance(state.get("_connections"), list):
            strategy = state.get("_connection_strategy")
            self._connections = (
                [(state["_connected_port"], strategy)] if strategy else []
            )

    @property
    def global_indices(self) -> List[int]:
        """Returns all global indices covered by this port (one per bit)."""
        if self.global_index is None:
            return []
        return list(range(self.global_index, self.global_index + self.width))

    def __hash__(self):
        """
        Generates a hash based on the circuit reference, port name and local index.

        Returns:
            int: Hash value for the port
        """
        return hash((id(self.circuit), self.name, self.index))

    def __eq__(self, other):
        """
        Compares two ports for equality based on circuit reference, name and
        local index. A port is equal to its copies, but not to another port of
        the circuit that has the same name.

        Args:
            other (Port): Another port to compare with

        Returns:
            bool: True if ports are equal, False otherwise
        """
        if not isinstance(other, Port):
            return False
        return (
            id(self.circuit) == id(other.circuit)
            and self.name == other.name
            and self.index == other.index
        )

    def connect(self, other_port: "Port", strategy: ConnectionStrategy):
        """
        Establishes a connection between this port and another port.

        A port can be connected to several others. Connecting it again to the
        same port replaces the earlier connection. Declaring a built-in
        connection from both ends counts once; if the two ends disagree on
        the weight, the port registered last in the module decides.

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
