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
from beyond_all_reason_environment.reinforcement_learning_environment import (
    ReinforcementLearningEnvironment,
    merge_commands,
    team_reward,
)
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import ObservationConfiguration
from beyond_all_reason_environment.scenario import FACTORY_CLEARANCE, base_centres, spawn_positions
from beyond_all_reason_environment.scenarios import combined_arms_commander_factories as scenario

MAP_SIZE = 2048.0
LABORATORY = Factory("armlab", RepeatQueue(("armpw",)))


def agents_configuration(played, **parts) -> ReinforcementLearningEnvironmentConfiguration:
    return ReinforcementLearningEnvironmentConfiguration(game=GameConfiguration(played, [Agent(), Agent()]), **parts)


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
    # 100 units alive at once and the 2 factories; AttackNearest's states: fire at will, manoeuvre.
    assert option.split("/") == [
        f"{team},40,800,102,2,1|armlab,5,armpw|armvp,5,armstump,armstump,armart" for team in (0, 1)
    ]
    assert ";" not in option


def test_the_script_says_whether_the_commander_moves():
    assert AttackNearest().gadget_script() == "attack_nearest,30,1"
    assert AttackNearest(move_commander=False).gadget_script() == "attack_nearest,30,0"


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
        # For the agents: a number of units without end, and a side without units that its factories save.
        lambda: agents_configuration(
            replace(scenario, teams=[replace(team, maximum_units=None) for team in scenario.teams])
        ),
        lambda: agents_configuration(replace(scenario, commander_death_ends_game=False)),
    ],
)
def test_what_cannot_work_is_refused(build):
    with pytest.raises(ValueError):
        build()


@pytest.mark.engine
def test_the_factories_build_until_the_limit(tmp_path):
    # Nobody attacks: the only limit is the units alive at once (10 and the 2 factories; one more when both ask at once).
    teams = [replace(team, maximum_units=10) for team in scenario.teams]
    game = GameConfiguration(
        replace(scenario, teams=teams, maximum_game_minutes=0.75), [AttackNearest(interval_seconds=600.0)] * 2
    )
    result = run_match(RunConfiguration(name="test", game=game).match_configuration(0), tmp_path / "match")
    assert all(statistics["unitsProduced"] in (12, 13) for statistics in result.team_statistics)


@pytest.mark.engine
def test_the_factories_go_on_once_units_are_dead(tmp_path):
    teams = [replace(team, maximum_units=10) for team in scenario.teams]
    game = GameConfiguration(
        replace(scenario, teams=teams, maximum_game_minutes=3.0), [AttackNearest(move_commander=False)] * 2
    )
    result = run_match(RunConfiguration(name="test", game=game).match_configuration(0), tmp_path / "match")
    assert all(statistics["unitsProduced"] > 20 for statistics in result.team_statistics)


def entity(identifier: int, team: int, name: str) -> dict:
    place = {"x": 0.5, "z": 0.5, "velocity_x": 0.0, "velocity_z": 0.0, "health": 100.0, "maximum_health": 100.0}
    return {"id": identifier, "team": team, "unit": name, **place}


def state(entities: list[dict], commands: str = "") -> dict:
    raw = {"episode": 0, "episode_frame": 64, "units": entities, "late_actions": 0, "commands": commands}
    merge_commands(raw)
    return raw


def test_the_lists_hold_the_units_built_and_the_factories():
    observation = agents_configuration(scenario, observation=ObservationConfiguration(version=3)).observation
    assert (observation.maximum_ally_units, observation.maximum_enemy_units) == (99, 100)
    assert (observation.maximum_ally_buildings, observation.maximum_enemy_buildings) == (2, 2)
    assert observation.maximum_buildings_per_enemy_allyteam == 2


def test_a_unit_that_leaves_a_factory_is_an_agent_never_used_before(monkeypatch):
    environment = ReinforcementLearningEnvironment(agents_configuration(scenario))
    assert environment.possible_agents == ["team0_unit_0", "team1_unit_0"]
    placed = [entity(1, 0, "armcom"), entity(2, 0, "armlab"), entity(3, 1, "armcom"), entity(4, 1, "armlab")]
    environment._agent_unit_ids = {"team0_unit_0": 1, "team1_unit_0": 3}
    environment.agents = list(environment._agent_unit_ids)
    environment._previous = state(placed)
    environment._initial = {0: (1.0, 1.0, 1), 1: (1.0, 1.0, 1)}
    sent = []
    monkeypatch.setattr(environment, "_send", sent.append)

    def step(entities, commands="", actions=None):
        monkeypatch.setattr(environment, "_receive_observation", lambda: state(entities, commands))
        return environment.step(actions or {})

    # A Pawn out of the factory, a Stout still in it: one agent more, without a reward yet.
    pawn, stout = entity(10, 0, "armpw"), entity(11, 0, "armstump")
    observations, rewards, terminations, _, infos = step([*placed, pawn, stout], "11,being_built,,")
    assert set(environment.agents) == set(observations) == set(infos) == {
        "team0_unit_0", "team0_unit_1", "team1_unit_0"
    }  # fmt: skip
    assert set(rewards) == set(terminations) == {"team0_unit_0", "team1_unit_0"}
    # It acts; it dies while the Stout comes out: the Stout takes the next agent.
    move = {"team0_unit_1": {"command": 1, "target": [0.25, 0.75]}}
    observations, rewards, *_ = step([*placed, stout], actions=move)
    assert sent[-1]["orders"] == "10,move,0.250000,0.750000"
    assert set(environment.agents) == {"team0_unit_0", "team0_unit_2", "team1_unit_0"}
    assert set(rewards) == {"team0_unit_0", "team0_unit_1", "team1_unit_0"}
    # The enemy commander dies: every agent ever born has the result, not the unit born at this very step.
    end = [unit for unit in [*placed, stout] if unit["id"] != 3]
    observations, rewards, terminations, *_ = step([*end, entity(12, 0, "armpw")])
    assert set(observations) == set(rewards) == {*(f"team0_unit_{rank}" for rank in range(3)), "team1_unit_0"}
    assert all(terminations.values()) and environment.agents == []


def _step(environment, entities, monkeypatch):
    monkeypatch.setattr(environment, "_receive_observation", lambda: state(entities))
    return environment.step({})


def _started(monkeypatch):
    """A game with its two commanders, and a Pawn of team 0 (its number: 10)."""
    environment = ReinforcementLearningEnvironment(agents_configuration(scenario))
    entities = [entity(1, 0, "armcom"), entity(3, 1, "armcom"), entity(10, 0, "armpw")]
    environment._agent_unit_ids = {"team0_unit_0": 1, "team1_unit_0": 3}
    environment.agents = list(environment._agent_unit_ids)
    environment._previous = state(entities[:2])
    environment._initial = {0: (1.0, 1.0, 1), 1: (1.0, 1.0, 1)}
    monkeypatch.setattr(environment, "_send", lambda message: None)
    _step(environment, entities, monkeypatch)
    assert set(environment.agents) == {"team0_unit_0", "team0_unit_1", "team1_unit_0"}
    return environment, entities


def test_a_unit_captured_changes_agent(monkeypatch):
    environment, (*commanders, pawn) = _started(monkeypatch)
    captured = {**pawn, "team": 1}
    observations, *_ = _step(environment, [*commanders, captured], monkeypatch)
    assert set(environment.agents) == set(observations) == {"team0_unit_0", "team1_unit_0", "team1_unit_1"}
    # Its former agent sees no more: the observation of a dead unit.
    assert not environment.final_observations(["team0_unit_1"])["team0_unit_1"]["self_chassis"].any()
    # Taken back: an agent again, not its first one.
    _step(environment, [*commanders, pawn], monkeypatch)
    assert set(environment.agents) == {"team0_unit_0", "team0_unit_2", "team1_unit_0"}


def test_the_number_of_a_dead_unit_can_come_back(monkeypatch):
    environment, (*commanders, pawn) = _started(monkeypatch)
    _step(environment, commanders, monkeypatch)
    _step(environment, [*commanders, pawn], monkeypatch)
    assert set(environment.agents) == {"team0_unit_0", "team0_unit_2", "team1_unit_0"}


def test_a_unit_of_the_previous_episode_still_dying_is_no_agent(monkeypatch):
    environment, entities = _started(monkeypatch)
    environment._leftovers = {50}
    dying = entity(50, 1, "armpw")
    observations, *_ = _step(environment, [*entities, dying], monkeypatch)
    assert set(observations) == {"team0_unit_0", "team0_unit_1", "team1_unit_0"}
    assert all(unit["id"] != 50 for unit in environment._previous["units"])
    _step(environment, entities, monkeypatch)  # gone
    observations, *_ = _step(environment, [*entities, dying], monkeypatch)  # its number on a new unit
    assert "team1_unit_1" in observations


def test_the_agents_go_on_with_the_next_numbers(monkeypatch):
    environment, entities = _started(monkeypatch)
    many = [*entities, *(entity(100 + index, 0, "armpw") for index in range(400))]
    observations, *_ = _step(environment, many, monkeypatch)
    assert set(observations) == {*(f"team0_unit_{rank}" for rank in range(402)), "team1_unit_0"}
    assert environment.observation_space("team0_unit_401").contains(observations["team0_unit_401"])


def test_a_unit_built_does_not_hide_a_kill():
    configuration = agents_configuration(scenario)
    configuration.rewards = replace(configuration.rewards, damage_dealt=0.0, damage_received=0.0)
    commanders = [entity(1, 0, "armcom"), entity(3, 1, "armcom")]
    before, after = state([*commanders, entity(5, 1, "armpw")]), state([*commanders, entity(6, 1, "armpw")])
    reward = team_reward(before, after, 1.0, 1.0, 1, configuration, ally_teams={0})
    assert reward == pytest.approx(configuration.rewards.kill)


@pytest.mark.engine
def test_agents_are_born_in_each_episode():
    limit = 8
    teams = [replace(team, maximum_units=limit) for team in scenario.teams]
    configuration = agents_configuration(
        replace(scenario, teams=teams, maximum_game_minutes=0.75), observation=ObservationConfiguration(version=3)
    )
    random = np.random.default_rng(0)
    with ReinforcementLearningEnvironment(configuration) as environment:
        for episode in range(3):
            # The second one is cut while its factories build; the third must start from nothing all the same.
            observations, _ = environment.reset(seed=episode)
            assert set(environment.agents) == {"team0_unit_0", "team1_unit_0"}
            seen, steps, most = set(environment.agents), 0, 0
            while environment.agents and not (episode == 1 and steps == 12):
                for agent in environment.agents:
                    # Its own factories, and the enemy's.
                    for group in ("actor_ally_alliance", "actor_enemy_alliance_1"):
                        assert observations[agent][f"{group}_building_mask"].sum() == 2, (agent, steps)
                actions = {
                    agent: {"command": 1, "target": random.uniform(0.3, 0.7, 2).astype(np.float32)}
                    for agent in environment.agents
                }
                observations, *_ = environment.step(actions)
                seen |= set(observations)
                most = max(most, *(sum(a.startswith(team) for a in environment.agents) for team in ("team0_", "team1_")))
                steps += 1
            if episode != 1:
                assert len(seen) >= 2 * limit  # the limit, and those that replace the dead
            else:
                assert 2 < len(seen) < 2 * limit
            assert most <= limit + 1
