"""Worker-local NEAT inference. Keep neat-python's topology and connection order."""

import neat
from neat import activations, aggregations
import numpy as np
from numba import njit
from simulation.jit_movement import _fill_live


# Compile the installed activation functions themselves. Custom functions
# (even ones registered under the same name) stay on neat-python's evaluator.
_ACTIVATIONS = (activations.tanh_activation, activations.sigmoid_activation,
                activations.relu_activation, activations.identity_activation)
_tanh, _sigmoid, _relu, _identity = (njit(inline="always")(fn) for fn in _ACTIVATIONS)


@njit(inline="always")
def _activate(inputs, previous, current, nodes, params, sources, weights):
    if inputs is not None:
        for i in range(len(inputs)):
            previous[i] = inputs[i]
            current[i] = inputs[i]
    for i in range(len(nodes)):
        target, start, stop, kind = nodes[i, 0], nodes[i, 1], nodes[i, 2], nodes[i, 3]
        total = 0.0
        for j in range(start, stop):
            total += previous[sources[j]] * weights[j]
        value = params[i, 0] + params[i, 1] * total
        if kind == 0:
            current[target] = _tanh(value)
        elif kind == 1:
            current[target] = _sigmoid(value)
        elif kind == 2:
            current[target] = _relu(value)
        else:
            current[target] = _identity(value)


@njit(cache=True)
def _advance(inputs, previous, current, start, outputs, actions, nodes, params, sources, weights):
    _activate(inputs, previous, current, nodes, params, sources, weights)
    if not actions:  # Public activate() reads all the values from the new buffer.
        return 0
    if outputs == 1:
        # Legacy single-output policies scale a tanh value to an action index.
        scaled = (current[start] + 1) * actions / 2
        if np.isnan(scaled):
            raise ValueError("Cannot convert a NaN NEAT output to an action")
        if np.isinf(scaled):
            raise OverflowError("Cannot convert an infinite NEAT output to an action")
        return int(max(0., min(actions - 1., scaled)))
    best = 0
    for i in range(1, outputs):
        if current[start + i] > current[start + best]:
            best = i  # Python max keeps the first output on ties.
    return best


@njit(cache=True)
def _live_action(values, movement, source, cells, food_column, kind, hp, supply, points, count, change,
                 outputs, actions, nodes, params, sources, weights):
    """The first 42 slots are the input frame of this stack's feed-forward graph."""
    _fill_live(values, movement, source, cells, food_column, kind, hp, supply, points, count, change)
    return _advance(None, values, values, 42, outputs, actions, nodes, params, sources, weights)


class CompiledNetwork:
    """A shared numeric graph with private, reusable activation buffers."""

    def __init__(self, plan, n_inputs, n_outputs, size, recurrent):
        self.plan = plan
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.recurrent = recurrent
        self.previous = np.zeros(size)
        # Feed-forward nodes read earlier nodes in the same pass. Recurrent
        # nodes always read the previous pass, even for an acyclic subgraph.
        self.current = np.zeros(size) if recurrent else self.previous
        # A feed-forward controller may let a stack fill its input slots in place.
        self.input_frame = None if recurrent else self.previous[:n_inputs]

    def fresh(self):
        return CompiledNetwork(self.plan, self.n_inputs, self.n_outputs, len(self.previous), self.recurrent)

    def reset(self):
        self.previous.fill(0)
        self.current.fill(0)

    def _step(self, inputs, actions):
        inputs = np.asarray(inputs, dtype=np.float64)
        if inputs.shape != (self.n_inputs,):
            raise ValueError(f"Expected {self.n_inputs} NEAT inputs, got shape {inputs.shape}")
        nodes, params, sources, weights = self.plan
        index = _advance(inputs, self.previous, self.current, self.n_inputs, self.n_outputs,
                         actions, nodes, params, sources, weights)
        self.previous, self.current = self.current, self.previous
        return index

    def activate_action(self, inputs, actions):
        if self.n_outputs != actions and self.n_outputs != 1:
            raise ValueError(f"Expected {actions} NEAT outputs, got {self.n_outputs}")
        if inputs is not None and inputs is self.input_frame:
            return _advance(None, self.previous, self.current, self.n_inputs, self.n_outputs, actions, *self.plan)
        return self._step(inputs, actions)

    def activate_live(self, animal, movement, cells, food_column, actions):
        """Fill the private input frame and evaluate it in one JIT call."""
        if self.recurrent or self.n_inputs != 42 or self.n_outputs not in (1, actions):
            raise ValueError("Live inference requires a compatible single-frame feed-forward network")
        nodes, params, sources, weights = self.plan
        return _live_action(self.previous, movement, animal.tile.in_map_position, cells, food_column,
                            animal.CREATURE_NORMALIZED_ID, animal.current_hp / animal.MAX_HP,
                            animal.current_food / animal.MAX_FOOD_SUPPLY,
                            animal.movement_points / animal.MAX_MOVEMENT_POINTS,
                            animal.species_cnt / animal.MAX_SPECIES_CNT, animal.species_cnt_change,
                            self.n_outputs, actions, nodes, params, sources, weights)

    def activate(self, inputs):
        self._step(inputs, 0)
        return self.previous[self.n_inputs:self.n_inputs + self.n_outputs].tolist()


def compile_network(network):
    """Pack a phenotype once, with a transparent fallback for unsupported rules."""
    slots = {key: i for i, key in enumerate([*network.input_nodes, *network.output_nodes])}
    nodes, params, sources, weights = [], [], [], []
    for key, activation, aggregation, bias, response, links in network.node_evals:
        if aggregation is not aggregations.sum_aggregation or activation not in _ACTIVATIONS:
            return network
        target = slots.setdefault(key, len(slots))
        start = len(sources)
        for source, weight in links:
            sources.append(slots.setdefault(source, len(slots)))
            weights.append(weight)
        nodes.append((target, start, len(sources), _ACTIVATIONS.index(activation)))
        params.append((bias, response))
    # Keep node metadata together and pass fewer arrays through the JIT boundary.
    plan = (np.asarray(nodes, dtype=np.intp).reshape(-1, 4),
            np.asarray(params, dtype=np.float64).reshape(-1, 2),
            np.asarray(sources, dtype=np.intp), np.asarray(weights, dtype=np.float64))
    return CompiledNetwork(plan, len(network.input_nodes), len(network.output_nodes),
                           len(slots), isinstance(network, neat.nn.RecurrentNetwork))


def build_network(genome, config, *, optimized=True):
    network_type = neat.nn.FeedForwardNetwork if config.genome_config.feed_forward else neat.nn.RecurrentNetwork
    network = network_type.create(genome, config)
    return compile_network(network) if optimized else network


def stack_network(model):
    """Each stack starts with zero memory, including new splits and respawns."""
    if isinstance(model, CompiledNetwork) and model.recurrent:
        return model.fresh()
    if isinstance(model, neat.nn.RecurrentNetwork):
        return neat.nn.RecurrentNetwork(model.input_nodes, model.output_nodes, model.node_evals)
    return model
