"""Dependency-free, seeded search baselines for equal-budget comparisons.

InferenceBench (arXiv:2607.20468) reported that an agent with a fixed budget can
lose to a simple hyperparameter search. This module supplies a deterministic
particle-swarm optimization (PSO) baseline over a declared mixed search space,
so an agent campaign can be compared against the same evaluation budget.

The module is pure CPU and uses only the standard library. It performs no I/O,
starts no process and touches no device. ``budget`` counts objective calls, not
wall time or tokens.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

DIRECTIONS = ("minimize", "maximize")
PARAMETER_KINDS = ("float", "integer", "choice")


class SearchBaselineError(ValueError):
    """The search space, budget or evaluation result is invalid."""


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SearchBaselineError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise SearchBaselineError(f"{name} must be a finite number")
    return number


def _choice_key(value: object) -> tuple[str, object]:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SearchBaselineError("choice values must be finite")
        return ("float", value)
    if isinstance(value, str):
        return ("str", value)
    raise SearchBaselineError("choice values must be strings, numbers or booleans")


@dataclass(frozen=True)
class SearchParameter:
    name: str
    kind: str
    low: int | float | None = None
    high: int | float | None = None
    choices: tuple[object, ...] = ()

    def as_dict(self) -> dict:
        result = {"name": self.name, "kind": self.kind}
        if self.kind == "choice":
            result["values"] = list(self.choices)
        else:
            result["min"] = self.low
            result["max"] = self.high
        return result


class SearchSpace:
    """A mixed continuous, integer and categorical search space."""

    def __init__(self, dimensions: Sequence[Mapping] | Mapping[str, Mapping]) -> None:
        if isinstance(dimensions, Mapping):
            raw = []
            for name, spec in dimensions.items():
                if not isinstance(spec, Mapping):
                    raise SearchBaselineError(f"dimension {name!r} must be an object")
                raw.append({"name": name, **spec})
        elif isinstance(dimensions, (list, tuple)):
            raw = list(dimensions)
        else:
            raise SearchBaselineError("dimensions must be a list or mapping")
        if not raw:
            raise SearchBaselineError("search space requires at least one dimension")
        parameters = []
        names = set()
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise SearchBaselineError(f"dimensions[{index}] must be an object")
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                raise SearchBaselineError(f"dimensions[{index}] requires a name")
            if name in names:
                raise SearchBaselineError(f"duplicate search dimension: {name}")
            names.add(name)
            kind = item.get("kind")
            if kind not in PARAMETER_KINDS:
                raise SearchBaselineError(
                    f"dimension {name!r} kind must be one of {', '.join(PARAMETER_KINDS)}"
                )
            if kind == "choice":
                values = item.get("values", item.get("choices"))
                if not isinstance(values, (list, tuple)) or not values:
                    raise SearchBaselineError(f"choice dimension {name!r} requires values")
                keys = [_choice_key(value) for value in values]
                if len(set(keys)) != len(keys):
                    raise SearchBaselineError(f"choice dimension {name!r} has duplicate values")
                parameters.append(SearchParameter(name=name, kind=kind, choices=tuple(values)))
                continue
            low = item.get("min", item.get("low"))
            high = item.get("max", item.get("high"))
            if low is None or high is None:
                raise SearchBaselineError(f"dimension {name!r} requires min and max")
            if kind == "integer":
                if type(low) is not int or type(high) is not int:
                    raise SearchBaselineError(
                        f"integer dimension {name!r} requires integer bounds"
                    )
            else:
                low = _finite(low, f"{name}.min")
                high = _finite(high, f"{name}.max")
            if low > high:
                raise SearchBaselineError(f"dimension {name!r} min exceeds max")
            parameters.append(SearchParameter(name=name, kind=kind, low=low, high=high))
        self.parameters = tuple(parameters)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(parameter.name for parameter in self.parameters)

    def __len__(self) -> int:
        return len(self.parameters)

    def describe(self) -> list[dict]:
        return [parameter.as_dict() for parameter in self.parameters]

    def encode(self, config: Mapping) -> list[float]:
        if not isinstance(config, Mapping) or set(config) != set(self.names):
            raise SearchBaselineError("config keys must match the declared search dimensions")
        vector = []
        for parameter in self.parameters:
            value = config[parameter.name]
            if parameter.kind == "choice":
                key = _choice_key(value)
                keys = [_choice_key(item) for item in parameter.choices]
                if key not in keys:
                    raise SearchBaselineError(
                        f"value {value!r} is outside choice dimension {parameter.name!r}"
                    )
                vector.append(keys.index(key) / len(parameter.choices))
            elif parameter.kind == "integer":
                if type(value) is not int or not parameter.low <= value <= parameter.high:
                    raise SearchBaselineError(
                        f"value {value!r} is outside integer dimension {parameter.name!r}"
                    )
                span = parameter.high - parameter.low
                vector.append(0.0 if span == 0 else (value - parameter.low) / span)
            else:
                number = _finite(value, parameter.name)
                if not parameter.low <= number <= parameter.high:
                    raise SearchBaselineError(
                        f"value {number!r} is outside dimension {parameter.name!r}"
                    )
                span = parameter.high - parameter.low
                vector.append(0.0 if span == 0 else (number - parameter.low) / span)
        return vector

    def decode(self, vector: Sequence[float]) -> dict:
        if not isinstance(vector, (list, tuple)) or len(vector) != len(self.parameters):
            raise SearchBaselineError("vector length must match the search space")
        config = {}
        for parameter, raw in zip(self.parameters, vector):
            position = min(1.0, max(0.0, _finite(raw, parameter.name)))
            if parameter.kind == "choice":
                index = min(len(parameter.choices) - 1, int(position * len(parameter.choices)))
                config[parameter.name] = parameter.choices[index]
            elif parameter.kind == "integer":
                width = parameter.high - parameter.low + 1
                value = parameter.low + min(width - 1, int(position * width))
                config[parameter.name] = min(parameter.high, value)
            else:
                config[parameter.name] = parameter.low + position * (
                    parameter.high - parameter.low
                )
        return config


@dataclass(frozen=True)
class _Particle:
    position: list[float]
    velocity: list[float]
    best_position: list[float]
    best_value: float


def _evaluate(evaluate: Callable[[dict], float], config: dict, *, direction: str) -> tuple[float, float]:
    value = _finite(evaluate(dict(config)), "evaluation")
    internal = value if direction == "maximize" else -value
    return value, internal


def run_pso(
    space: SearchSpace,
    evaluate: Callable[[dict], float],
    *,
    budget: int,
    direction: str = "maximize",
    seed: int = 0,
    particles: int | None = None,
    inertia: float = 0.7,
    cognitive: float = 1.5,
    social: float = 1.5,
    velocity_limit: float = 0.5,
) -> dict:
    """Run deterministic PSO for at most ``budget`` objective evaluations.

    The result records every evaluated configuration in order and the best
    configuration seen. Ties keep the first configuration evaluated.
    """
    if not isinstance(space, SearchSpace):
        raise SearchBaselineError("space must be a SearchSpace")
    if not callable(evaluate):
        raise SearchBaselineError("evaluate must be callable")
    if type(budget) is not int or budget < 1:
        raise SearchBaselineError("budget must be a positive integer")
    if direction not in DIRECTIONS:
        raise SearchBaselineError("direction must be 'minimize' or 'maximize'")
    if type(seed) is not int:
        raise SearchBaselineError("seed must be an integer")
    inertia = _finite(inertia, "inertia")
    cognitive = _finite(cognitive, "cognitive")
    social = _finite(social, "social")
    velocity_limit = _finite(velocity_limit, "velocity_limit")
    if inertia < 0 or cognitive < 0 or social < 0:
        raise SearchBaselineError("PSO coefficients must be nonnegative")
    if velocity_limit <= 0:
        raise SearchBaselineError("velocity_limit must be positive")
    if particles is None:
        particles = min(budget, max(4, 2 * len(space)))
    if type(particles) is not int or particles < 1:
        raise SearchBaselineError("particles must be a positive integer")

    rng = random.Random(seed)
    dimension = len(space)
    swarm: list[_Particle] = []
    history: list[dict] = []
    best_config = None
    best_value = None
    best_internal = -math.inf

    for _ in range(particles):
        if len(history) >= budget:
            break
        position = [rng.random() for _ in range(dimension)]
        velocity = [0.0 for _ in range(dimension)]
        config = space.decode(position)
        value, internal = _evaluate(evaluate, config, direction=direction)
        history.append({"evaluation": len(history) + 1, "config": config, "value": value})
        if best_config is None or internal > best_internal:
            best_config = dict(config)
            best_value = value
            best_internal = internal
        swarm.append(_Particle(position, velocity, list(position), internal))

    if not swarm:
        raise SearchBaselineError("PSO could not initialize a single particle")

    global_best = max(swarm, key=lambda particle: particle.best_value).best_position
    while len(history) < budget:
        for index, particle in enumerate(swarm):
            if len(history) >= budget:
                break
            position, velocity = [], []
            for j in range(dimension):
                inertial = inertia * particle.velocity[j]
                toward_best = cognitive * rng.random() * (
                    particle.best_position[j] - particle.position[j]
                )
                toward_global = social * rng.random() * (global_best[j] - particle.position[j])
                step = min(velocity_limit, max(-velocity_limit, inertial + toward_best + toward_global))
                velocity.append(step)
                position.append(min(1.0, max(0.0, particle.position[j] + step)))
            config = space.decode(position)
            value, internal = _evaluate(evaluate, config, direction=direction)
            history.append({"evaluation": len(history) + 1, "config": config, "value": value})
            improved = internal > particle.best_value
            best_position = position if improved else particle.best_position
            best_particle_value = internal if improved else particle.best_value
            swarm[index] = _Particle(
                position=position,
                velocity=velocity,
                best_position=best_position,
                best_value=best_particle_value,
            )
            if internal > best_internal:
                best_config = dict(config)
                best_value = value
                best_internal = internal
                global_best = list(best_position)
    return {
        "method": "pso",
        "direction": direction,
        "seed": seed,
        "budget": budget,
        "evaluations": len(history),
        "space": space.describe(),
        "best": {"config": best_config, "value": best_value},
        "history": history,
    }
