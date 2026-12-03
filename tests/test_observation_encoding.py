"""The encoding by tables (encode_observations) gives what the encoding unit by unit gave
(reference_observation_encoding.py), value for value, in every version."""

from dataclasses import replace

import numpy as np
import pytest

from beyond_all_reason_environment.reinforcement_learning_environment import encode_observation, encode_observations

from .observation_fixture import MAP_SIZE, RAW
from .reference_observation_encoding import encode_observation_unit_by_unit
from .test_observation_versions import RAW_WITH_COMMANDERS, commander_arena

UNIT_TYPES = RAW_WITH_COMMANDERS["unit_types"]
NAMES = list(UNIT_TYPES)  # armpw, armstump, armllt (a building), armcom
COMMANDS = ("none", "move", "fight", "attack", "stop", "patrol")
# The alliance of each of the 4 teams: three alliances (the scenario's), two, two again otherwise.
ALLYTEAMS = ([0, 0, 1, 2], [0, 1, 0, 1], [1, 0, 0, 1])


def random_raw(random: np.random.Generator) -> dict:
    """A game state of 1 to 40 units of the 4 teams, on positions of a coarse grid (units at the same place, at the
    same distance), some without target, some of no health."""
    units = []
    for identifier in random.permutation(np.arange(1, 200))[: random.integers(1, 41)].tolist():
        target = None if random.random() < 0.4 else (float(random.random()), float(random.random()))
        maximum_health = float(random.choice([0.0, 370.0, 1900.0]))
        units.append(
            {
                "id": identifier,
                "team": int(random.integers(0, 4)),
                "unit": str(random.choice(NAMES)),
                "x": float(random.integers(0, 9)) / 8 if random.random() < 0.5 else float(random.random()),
                "z": float(random.integers(0, 9)) / 8 if random.random() < 0.5 else float(random.random()),
                "velocity_x": float(random.normal()),
                "velocity_z": float(random.normal()),
                "health": float(random.random() * maximum_health),
                "maximum_health": maximum_health,
                "command": str(random.choice(COMMANDS)),
                "target_x": None if target is None else target[0],
                "target_z": None if target is None else target[1],
            }
        )
    return {
        **RAW,
        "episode": int(random.integers(0, 1000)),
        "episode_frame": int(random.integers(0, 30000)),
        "frames_since_previous_decision": int(random.integers(0, 64)),
        "units": units,
        "unit_types": UNIT_TYPES,
    }


def observation_configuration(version: int, random: np.random.Generator, commander_death_ends_game: bool):
    """commander_arena with the rows of every list drawn small or large (lists cut, critic draws, empty rows)."""
    base = commander_arena(commander_death_ends_game)

    def rows() -> int:
        return int(random.choice([0, 1, 2, 5, 40]))

    return replace(
        base,
        observation=replace(
            base.observation,
            version=version,
            maximum_ally_units=rows(),
            maximum_enemy_units=rows(),
            maximum_ally_buildings=rows(),
            maximum_enemy_buildings=rows(),
            maximum_units_per_enemy_allyteam=rows(),
            maximum_buildings_per_enemy_allyteam=rows(),
            maximum_weapons_per_unit=int(random.choice([1, 2, 3])),
            maximum_enemy_alliances=2,
        ),
    )


def assert_equal(observation: dict, reference: dict) -> None:
    assert list(observation) == list(reference)
    for key, values in reference.items():
        assert observation[key].dtype == values.dtype, key
        assert np.array_equal(observation[key], values), key


@pytest.mark.parametrize("version", [1, 2, 3])
def test_the_tables_give_what_the_encoding_unit_by_unit_gave(version):
    random = np.random.default_rng(version)
    compared = 0
    for _ in range(150):
        raw = random_raw(random)
        configuration = observation_configuration(version, random, bool(random.random() < 0.5))
        allyteams = ALLYTEAMS[int(random.integers(0, len(ALLYTEAMS)))]
        # Every unit, and a dead one (no unit of that number).
        observers = [(unit["id"], unit["unit"], None) for unit in raw["units"]] + [(500, "armpw", None)]
        observations = encode_observations(raw, observers, configuration, MAP_SIZE, allyteams)
        for (unit_id, name, _), observation in zip(observers, observations, strict=True):
            reference = encode_observation_unit_by_unit(raw, unit_id, name, configuration, MAP_SIZE, allyteams)
            assert_equal(observation, reference)
            compared += 1
    assert compared > 1000


def test_each_team_of_agents_keeps_its_own_observation_among_the_others():
    random = np.random.default_rng(7)
    raw = random_raw(random)
    seen_by = [observation_configuration(version, random, True) for version in (1, 3)]
    configuration = seen_by[0]
    observers = [
        (unit["id"], unit["unit"], seen_by[index % 2].observation) for index, unit in enumerate(raw["units"])
    ]
    observations = encode_observations(raw, observers, configuration, MAP_SIZE, ALLYTEAMS[0])
    for (unit_id, name, seeing), observation in zip(observers, observations, strict=True):
        reference = encode_observation_unit_by_unit(raw, unit_id, name, configuration, MAP_SIZE, ALLYTEAMS[0], seeing)
        assert_equal(observation, reference)


def test_the_critic_keys_are_not_shared_between_observations():
    configuration = commander_arena(True)
    first, second = encode_observations(
        RAW_WITH_COMMANDERS, [(1, "armpw", None), (2, "armpw", None)], configuration, MAP_SIZE
    )
    first["critic_ally_alliance_units_state"][:] = -1
    assert np.array_equal(
        second["critic_ally_alliance_units_state"],
        encode_observation(RAW_WITH_COMMANDERS, 2, "armpw", configuration, MAP_SIZE)["critic_ally_alliance_units_state"],
    )
