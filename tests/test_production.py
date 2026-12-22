"""Factories, income and random bases (production.py, scenario.RandomBases): without the engine; one game with it
(`pytest -m engine`)."""

from dataclasses import replace

import numpy as np
import pytest

from beyond_all_reason_environment import (
    Agent,
    AttackNearest,
    Factory,
    GameConfiguration,
    Income,
    RandomBases,
    ReinforcementLearningEnvironmentConfiguration,
    RepeatQueue,
    RunConfiguration,
    TeamConfiguration,
)
from beyond_all_reason_environment.match import run_match
from beyond_all_reason_environment.scenario import FACTORY_CLEARANCE, base_centres, spawn_positions
from beyond_all_reason_environment.scenarios import combined_arms_commander_factories as scenario

MAP_SIZE = 2048.0
LABORATORY = Factory("armlab", RepeatQueue(("armpw",)))


def test_the_bases_are_apart_inside_the_map_and_every_placement_comes_out():
    random = np.random.default_rng(0)
    directions = []
    for _ in range(300):
        first, second = base_centres(scenario, random)
        assert np.hypot(*(first - second)) >= scenario.random_bases.minimum_distance
        for centre in (first, second):
            assert (centre >= scenario.random_bases.radius).all()
            assert (centre <= MAP_SIZE - scenario.random_bases.radius).all()
        directions.append(np.arctan2(*(second - first)[::-1]))
    # Team 1 seen from team 0: in the eight directions, none rare.
    counts = np.histogram(directions, bins=8, range=(-np.pi, np.pi))[0]
    assert counts.min() > 300 / 8 / 3


def test_units_start_in_their_base_off_the_factories_and_factories_come_last():
    spawns = spawn_positions(scenario, np.random.default_rng(1))
    assert spawns == spawn_positions(scenario, np.random.default_rng(1))
    for team in (0, 1):
        entries = [spawn for spawn in spawns if spawn["team"] == team]
        assert [entry["unit"] for entry in entries[-2:]] == ["armlab", "armvp"]
        assert len(entries) == scenario.placed_units(team) + 2
        positions = np.array([[entry["x"], entry["z"]] for entry in entries]) * MAP_SIZE
        factories, units = positions[-2:], positions[:-2]
        assert np.hypot(*(factories[0] - factories[1])) >= 2 * FACTORY_CLEARANCE - 1e-6
        assert (np.linalg.norm(units[:, None] - factories[None], axis=-1) >= FACTORY_CLEARANCE).all()
        assert (np.linalg.norm(units - factories.mean(axis=0), axis=1) <= scenario.random_bases.radius).all()


def test_three_teams_have_their_bases_too():
    three = replace(scenario, teams=[*scenario.teams, scenario.teams[0]])
    centres = base_centres(three, np.random.default_rng(0))
    assert len(centres) == 3
    impossible = replace(scenario, random_bases=RandomBases(minimum_distance=5000.0))
    with pytest.raises(ValueError, match="do not fit"):
        base_centres(impossible, np.random.default_rng(0))


def test_the_production_reaches_the_gadget():
    match = RunConfiguration(name="test", game=GameConfiguration(scenario, [AttackNearest(), AttackNearest()]))
    option = match.match_configuration(0).extra_mod_options["reinforcement_learning_production"]
    # The commander placed, of 100 units: 99 to build; AttackNearest's states: fire at will, manoeuvre.
    assert option.split("/") == [
        f"{team},40,800,99,2,1|armlab,5,armpw|armvp,5,armstump,armstump,armart" for team in (0, 1)
    ]
    assert ";" not in option


def test_only_a_commander_kept_back_changes_the_script():
    assert AttackNearest().gadget_script() == "attack_nearest,30"
    assert AttackNearest(keep_commander_back=True).gadget_script() == "attack_nearest,30,1"


@pytest.mark.parametrize(
    "build",
    [
        lambda: TeamConfiguration(factories=[LABORATORY], income=Income()),  # a normal start
        lambda: TeamConfiguration(units={"armpw": 1}, factories=[LABORATORY]),  # no income
        lambda: TeamConfiguration(units={"armpw": 5}, maximum_units=4),
        lambda: replace(scenario, random_bases=None),  # factories without a base
        lambda: replace(scenario, flat_map_squares=None),  # a map of unknown size
        lambda: RepeatQueue(()),
        lambda: Income(metal_per_second=-1.0),
        lambda: Factory("armlab", RepeatQueue(("armpw",)), build_speed=0.0),
        lambda: RandomBases(radius=100.0),
        # The agents of units built during the game do not exist yet.
        lambda: ReinforcementLearningEnvironmentConfiguration(game=GameConfiguration(scenario, [Agent(), Agent()])),
    ],
)
def test_what_cannot_work_is_refused(build):
    with pytest.raises(ValueError):
        build()


@pytest.mark.engine
def test_the_factories_build_until_the_limit(tmp_path):
    # Nobody attacks: the only limit is the number of units (the commander and 9 built; the factories are counted too).
    teams = [replace(team, maximum_units=10) for team in scenario.teams]
    game = GameConfiguration(
        replace(scenario, teams=teams, maximum_game_minutes=0.75), [AttackNearest(interval_seconds=600.0)] * 2
    )
    result = run_match(RunConfiguration(name="test", game=game).match_configuration(0), tmp_path / "match")
    assert [statistics["unitsProduced"] for statistics in result.team_statistics] == [12, 12]
