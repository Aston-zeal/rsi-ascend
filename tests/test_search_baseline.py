"""Seeded PSO search baseline over mixed search spaces (offline)."""

import math

import pytest

from rsi_ascend.search_baseline import SearchBaselineError, SearchSpace, run_pso


def mixed_space():
    return SearchSpace([
        {"name": "max_num_seqs", "kind": "integer", "min": 1, "max": 32},
        {"name": "gpu_memory_utilization", "kind": "float", "min": 0.5, "max": 0.95},
        {"name": "attention_backend", "kind": "choice", "values": ["flash", "triton"]},
    ])


def test_space_describes_and_round_trips_mixed_values():
    space = mixed_space()
    assert space.names == ("max_num_seqs", "gpu_memory_utilization", "attention_backend")
    assert len(space) == 3
    assert space.describe()[2]["values"] == ["flash", "triton"]
    for config in [
        {"max_num_seqs": 1, "gpu_memory_utilization": 0.5, "attention_backend": "flash"},
        {"max_num_seqs": 32, "gpu_memory_utilization": 0.95, "attention_backend": "triton"},
        {"max_num_seqs": 17, "gpu_memory_utilization": 0.73, "attention_backend": "triton"},
    ]:
        vector = space.encode(config)
        assert all(0.0 <= value <= 1.0 for value in vector)
        decoded = space.decode(vector)
        assert decoded["max_num_seqs"] == config["max_num_seqs"]
        assert decoded["attention_backend"] == config["attention_backend"]
        assert decoded["gpu_memory_utilization"] == pytest.approx(config["gpu_memory_utilization"])
    mapping_space = SearchSpace({"flag": {"kind": "choice", "values": [False, True]}})
    assert mapping_space.decode(mapping_space.encode({"flag": True})) == {"flag": True}


@pytest.mark.parametrize("dimensions", [
    [],
    [{"name": "x", "kind": "other", "min": 0, "max": 1}],
    [{"name": "x", "kind": "float", "min": 1, "max": 0}],
    [{"name": "x", "kind": "integer", "min": 0.5, "max": 2}],
    [{"name": "x", "kind": "choice", "values": []}],
    [{"name": "x", "kind": "choice", "values": ["a", "a"]}],
    [{"name": "x", "kind": "float", "min": 0, "max": 1},
     {"name": "x", "kind": "float", "min": 0, "max": 1}],
])
def test_rejects_invalid_spaces(dimensions):
    with pytest.raises(SearchBaselineError):
        SearchSpace(dimensions)


def test_rejects_out_of_space_configs_and_bad_vectors():
    space = mixed_space()
    with pytest.raises(SearchBaselineError, match="keys"):
        space.encode({"max_num_seqs": 1})
    with pytest.raises(SearchBaselineError, match="integer dimension"):
        space.encode({"max_num_seqs": 0, "gpu_memory_utilization": 0.5,
                      "attention_backend": "flash"})
    with pytest.raises(SearchBaselineError, match="choice dimension"):
        space.encode({"max_num_seqs": 1, "gpu_memory_utilization": 0.5,
                      "attention_backend": "other"})
    with pytest.raises(SearchBaselineError, match="vector length"):
        space.decode([0.5])
    with pytest.raises(SearchBaselineError, match="finite"):
        space.decode([float("nan"), 0.5, 0.5])


def test_pso_is_deterministic_budgeted_and_finds_quadratic_optimum():
    space = SearchSpace([
        {"name": "x", "kind": "float", "min": -2.0, "max": 2.0},
        {"name": "y", "kind": "float", "min": -2.0, "max": 2.0},
    ])

    def objective(config):
        return -((config["x"] - 1.2) ** 2) - ((config["y"] + 0.7) ** 2)

    first = run_pso(space, objective, budget=80, direction="maximize", seed=7, particles=12)
    second = run_pso(space, objective, budget=80, direction="maximize", seed=7, particles=12)
    assert first == second
    assert first["evaluations"] == 80 == len(first["history"])
    assert [row["evaluation"] for row in first["history"]] == list(range(1, 81))
    assert first["best"]["value"] == max(row["value"] for row in first["history"])
    assert first["best"]["value"] > -0.05
    assert first["best"]["config"]["x"] == pytest.approx(1.2, abs=0.2)
    assert first["best"]["config"]["y"] == pytest.approx(-0.7, abs=0.2)
    assert first["method"] == "pso" and first["budget"] == 80


def test_pso_minimize_and_mixed_space():
    space = mixed_space()

    def objective(config):
        penalty = abs(config["max_num_seqs"] - 12)
        penalty += abs(config["gpu_memory_utilization"] - 0.8)
        penalty += 0.0 if config["attention_backend"] == "triton" else 0.5
        return penalty

    result = run_pso(space, objective, budget=60, direction="minimize", seed=3, particles=10)
    assert result["evaluations"] == 60
    assert result["best"]["value"] < 0.1
    config = result["best"]["config"]
    assert isinstance(config["max_num_seqs"], int)
    assert isinstance(config["gpu_memory_utilization"], float)
    assert config["attention_backend"] in ("flash", "triton")
    assert result["best"]["value"] == min(row["value"] for row in result["history"])


def test_budget_smaller_than_particles_stops_at_budget():
    space = SearchSpace([{"name": "x", "kind": "float", "min": 0.0, "max": 1.0}])
    result = run_pso(space, lambda config: config["x"], budget=3, seed=1, particles=20)
    assert result["evaluations"] == 3
    assert len(result["history"]) == 3


def test_tie_keeps_first_evaluated_configuration():
    space = SearchSpace([{"name": "x", "kind": "float", "min": 0.0, "max": 1.0}])
    result = run_pso(space, lambda config: 5.0, budget=10, seed=1, particles=4)
    assert result["best"]["value"] == 5.0
    assert result["best"]["config"] == result["history"][0]["config"]


@pytest.mark.parametrize("kwargs", [
    {"budget": 0},
    {"budget": True},
    {"budget": 10, "direction": "sideways"},
    {"budget": 10, "seed": True},
    {"budget": 10, "particles": 0},
    {"budget": 10, "inertia": -0.1},
    {"budget": 10, "velocity_limit": 0},
])
def test_rejects_invalid_pso_arguments(kwargs):
    space = SearchSpace([{"name": "x", "kind": "float", "min": 0.0, "max": 1.0}])
    with pytest.raises(SearchBaselineError):
        run_pso(space, lambda config: config["x"], **kwargs)


@pytest.mark.parametrize("value", [math.nan, math.inf, True, "1"])
def test_rejects_nonfinite_or_non_numeric_evaluations(value):
    space = SearchSpace([{"name": "x", "kind": "float", "min": 0.0, "max": 1.0}])
    with pytest.raises(SearchBaselineError, match="evaluation"):
        run_pso(space, lambda config: value, budget=2)
