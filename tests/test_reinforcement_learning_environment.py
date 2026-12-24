"""Reinforcement learning environment: encoding, rewards and spawns without the engine; one end-to-end check with it
(marker "engine", run with `pytest -m engine`)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from beyond_all_reason_environment.controllers import (
    Agent,
    AttackNearest,
    BuiltInArtificialIntelligence,
    Controller,
    DoNothing,
    HoldAndFire,
    Passive,
)
from beyond_all_reason_environment.engine_configuration import EngineConfiguration, GraphicsConfiguration
from beyond_all_reason_environment.game import (
    GameConfiguration,
    controller_mod_options,
    unit_states,
)
from beyond_all_reason_environment.game_extension import extension_game_name, write_game_extension
from beyond_all_reason_environment.installation import GAME_VERSION
from beyond_all_reason_environment.reinforcement_learning_environment import (
    CONTEXT_FEATURES,
    NUMBER_OF_ARMOR_TYPES,
    ReinforcementLearningEnvironment,
    chassis_feature_names,
    encode_observation,
    merge_commands,
    relative_allyteams,
    side_defeated,
    state_feature_names,
    team_reward,
    visibility,
    weapon_feature_names,
)
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
    COMMANDS,
    ActionConfiguration,
    ObservationConfiguration,
    ReinforcementLearningEnvironmentConfiguration,
    RewardWeights,
)
from beyond_all_reason_environment.scenario import (
    SPAWN_MARGIN,
    ScenarioConfiguration,
    SpawnZone,
    TeamConfiguration,
    spawn_positions,
)
from beyond_all_reason_environment.units import units
from beyond_all_reason_environment.scenarios import (
    combined_arms_arena,
    combined_arms_commander_arena,
    five_versus_five,
    five_versus_one_to_five_arena,
    one_versus_one,
)

MAP_SIZE = (6144.0, 4096.0)


def environment_configuration(
    scenario: ScenarioConfiguration = five_versus_five, controllers: list[Controller] | None = None, **parts
) -> ReinforcementLearningEnvironmentConfiguration:
    """``scenario`` with the agents on team 0 and HoldAndFire opponents, unless ``controllers`` says otherwise."""
    controllers = controllers or [Agent(), *[HoldAndFire()] * (len(scenario.teams) - 1)]
    return ReinforcementLearningEnvironmentConfiguration(game=GameConfiguration(scenario, controllers), **parts)


def unit(identifier: int, team: int, x: float, z: float, health: float = 370.0, command: str = "none") -> dict:
    return {
        "id": identifier,
        "team": team,
        "unit": "armpw",
        "x": x,
        "z": z,
        "velocity_x": 0.0,
        "velocity_z": 0.0,
        "health": health,
        "maximum_health": 370.0,
        "command": command,
        "target_x": None,
        "target_z": None,
    }


def raw_observation(units: list[dict]) -> dict:
    return {
        "episode": 0,
        "episode_frame": 64,
        "frames_since_previous_decision": 32,
        "units": units,
        "unit_types": {
            "armpw": {
                "speed": 87.0,
                "weapon_range": 180.0,
                "sight": 429.0,
                "maximum_health": 370.0,
                "armor_type": 2,
                "can_move": 1,
                "weapons": [
                    {
                        "range": 180.0,
                        "reload": 2.0,
                        "aoe": 12.0,
                        "paralyzed": 0,
                        "damage_per_type": [10.0, 20.0, 50.0],
                    }
                ],
            }
        },
        "late_actions": 0,
    }


def test_observation_separates_allies_and_enemies_nearest_first():
    configuration = environment_configuration(
        observation=ObservationConfiguration(maximum_ally_units=3, maximum_enemy_units=3)
    )
    chassis_names = chassis_feature_names(configuration.observation)
    state_names = state_feature_names(configuration.observation)
    # unit 1 = observer (team 0, x=0.40)
    # unit 2 = ally (team 0, x=0.41, nearest ally)
    # unit 3 = enemy (team 1, x=0.60, farther enemy)
    # unit 4 = enemy (team 1, x=0.45, 185 HP, nearest enemy)
    raw = raw_observation(
        [unit(1, 0, 0.40, 0.50), unit(2, 0, 0.41, 0.50), unit(3, 1, 0.60, 0.50), unit(4, 1, 0.45, 0.50, 185.0)]
    )

    observation = encode_observation(raw, 1, "armpw", configuration, MAP_SIZE)

    n_chassis = len(chassis_names)
    n_state = len(state_names)
    n_weapon = len(weapon_feature_names(configuration.observation))
    max_ally = configuration.observation.maximum_ally_units
    max_enemy = configuration.observation.maximum_enemy_units
    max_weapons = configuration.observation.maximum_weapons_per_unit

    assert observation["self_chassis"].shape == (n_chassis,)
    assert observation["self_state"].shape == (n_state,)
    assert observation["context"].shape == (len(CONTEXT_FEATURES),)
    assert observation["ally_units_chassis"].shape == (max_ally, n_chassis)
    assert observation["ally_units_state"].shape == (max_ally, n_state)
    assert observation["enemy_units_chassis"].shape == (max_enemy, n_chassis)
    assert observation["enemy_units_state"].shape == (max_enemy, n_state)
    assert observation["self_weapons"].shape == (max_weapons, n_weapon)

    # Only one ally, two enemies.
    assert observation["ally_unit_mask"].tolist() == [1, 0, 0]
    assert observation["enemy_unit_mask"].tolist() == [1, 1, 0]

    x_idx = state_names.index("x")
    assert observation["ally_units_state"][0, x_idx] == pytest.approx(0.41)
    assert [observation["enemy_units_state"][row, x_idx] for row in range(2)] == pytest.approx([0.45, 0.60])

    # Nearest enemy (unit 4) checks.
    health_idx = state_names.index("health_fraction")
    rel_x_idx = state_names.index("relative_x")
    assert observation["enemy_units_state"][0, health_idx] == pytest.approx(0.5)
    # relative_x = (0.45 - 0.40) * MAP_SIZE[0] / DISTANCE_SCALE = 0.05 * 6144 / 512 = 0.6
    assert observation["enemy_units_state"][0, rel_x_idx] == pytest.approx(0.6)

    # Weapon present in self_weapons slot 0, absent in slot 1.
    assert observation["self_weapon_mask"][0] == 1.0
    assert observation["self_weapon_mask"][1] == 0.0

    # Context: weapon range as a fraction of the map width.
    context = dict(zip(CONTEXT_FEATURES, observation["context"], strict=True))
    assert context["decision_interval_ratio"] == pytest.approx(1.0)

    # Chassis: armor type one-hot for armpw (armor_type=2 → index 2 is 1.0).
    armor_idx = chassis_names.index("armor_type_2")
    assert observation["self_chassis"][armor_idx] == pytest.approx(1.0)
    assert observation["self_chassis"][chassis_names.index("armor_type_0")] == pytest.approx(0.0)

    # Weapon damage per armor type (damage_per_type=[10, 20, 50], normalized /1000).
    damage_idx = weapon_feature_names(configuration.observation).index("damage_armor_2")
    assert observation["self_weapons"][0, damage_idx] == pytest.approx(50.0 / 1000.0)


def test_dead_agent_gets_an_empty_observation_and_masks_follow_the_configuration():
    configuration = environment_configuration(action=ActionConfiguration(commands={"default": ["continue", "move"]}))
    observation = encode_observation(raw_observation([unit(2, 1, 0.5, 0.5)]), 1, "armpw", configuration, MAP_SIZE)

    assert not observation["self_chassis"].any()
    assert not observation["self_state"].any()
    assert not observation["ally_unit_mask"].any()
    assert not observation["enemy_unit_mask"].any()
    assert observation["command_mask"].tolist() == [float(command in ("continue", "move")) for command in COMMANDS]


def test_team_reward_counts_damage_kills_and_victory():
    configuration = environment_configuration()
    before = raw_observation([unit(1, 0, 0.4, 0.5), unit(2, 1, 0.6, 0.5), unit(3, 1, 0.6, 0.6)])
    damaged = raw_observation([unit(1, 0, 0.4, 0.5, 300.0), unit(2, 1, 0.6, 0.5, 185.0), unit(3, 1, 0.6, 0.6)])
    won = raw_observation([unit(1, 0, 0.4, 0.5, 300.0)])

    reward = team_reward(before, damaged, 740.0, 370.0, 2, configuration, ally_teams={0})
    assert reward == pytest.approx(185 / 740 - 70 / 370)

    final = team_reward(damaged, won, 740.0, 370.0, 2, configuration, ally_teams={0})
    assert final == pytest.approx((185 + 370) / 740 + 0.5 * 2 / 2 + 1.0)

    # Both sides destroyed in the same step: a draw, no victory or defeat bonus.
    draw = team_reward(damaged, raw_observation([]), 740.0, 370.0, 2, configuration, ally_teams={0})
    assert draw == pytest.approx((185 + 370) / 740 - 300 / 370 + 0.5 * 2 / 2)


def test_spawns_put_agents_first_facing_the_opponent():
    scenario = ScenarioConfiguration(
        teams=[
            TeamConfiguration(units={"armpw": 3}),
            TeamConfiguration(units={"corak": 2}),
        ]
    )
    spawns = spawn_positions(scenario, np.random.default_rng(0))

    assert [spawn["team"] for spawn in spawns] == [0, 0, 0, 1, 1]
    assert all(spawn["x"] < 0.5 for spawn in spawns[:3]) and all(spawn["x"] > 0.5 for spawn in spawns[3:])
    assert spawns == spawn_positions(scenario, np.random.default_rng(0))


def test_spawn_depth_takes_a_share_of_the_alliance_band_from_the_edge():
    scenario = ScenarioConfiguration(
        teams=[TeamConfiguration(units={"armpw": 200}, spawn_depth=0.2), TeamConfiguration(units={"armpw": 200})]
    )
    west, east = scenario.spawn_zone(0), scenario.spawn_zone(1)
    assert west.x_minimum == pytest.approx(SPAWN_MARGIN)
    assert west.x_maximum == pytest.approx(SPAWN_MARGIN + 0.2 * (0.5 - SPAWN_MARGIN))
    # Depth 1: the whole east half (the margin apart), and the whole height.
    assert (east.x_minimum, east.x_maximum) == pytest.approx((0.5, 1 - SPAWN_MARGIN))
    assert (east.z_minimum, east.z_maximum) == pytest.approx((SPAWN_MARGIN, 1 - SPAWN_MARGIN))
    spawns = spawn_positions(scenario, np.random.default_rng(0))
    for spawn in spawns:
        zone = scenario.spawn_zone(spawn["team"])
        assert zone.x_minimum <= spawn["x"] <= zone.x_maximum and zone.z_minimum <= spawn["z"] <= zone.z_maximum
    # Random inside the zone, the same for the same seed.
    assert len({spawn["x"] for spawn in spawns}) == 400
    assert spawns == spawn_positions(scenario, np.random.default_rng(0))


def test_a_spawn_zone_may_be_a_point():
    assert [(spawn["x"], spawn["z"]) for spawn in spawn_positions(one_versus_one, np.random.default_rng(3))] == [
        (0.0, 0.5),
        (1.0, 0.5),
    ]
    with pytest.raises(ValueError):
        SpawnZone(0.6, 0.4)
    with pytest.raises(ValueError):
        TeamConfiguration(spawn_depth=1.5)


def test_a_number_of_units_may_be_drawn_for_each_game():
    random = np.random.default_rng(0)
    opponents = [
        sum(spawn["team"] == 1 for spawn in spawn_positions(five_versus_one_to_five_arena, random)) for _ in range(200)
    ]
    assert set(opponents) == {1, 2, 3, 4, 5}
    # The observation is sized for the largest number; the agents' team stays at 5.
    assert five_versus_one_to_five_arena.units_per_allyteam() == [5, 5]
    observation = environment_configuration(five_versus_one_to_five_arena, [Agent(), AttackNearest()]).observation
    assert observation.maximum_enemy_units == 5
    for count in [(0, 3), (3, 2)]:
        with pytest.raises(ValueError):
            TeamConfiguration(units={"armpw": count})


def test_the_teams_of_the_agents_need_fixed_numbers_of_units():
    with pytest.raises(ValueError, match="fixed"):
        environment_configuration(five_versus_one_to_five_arena, [AttackNearest(), Agent()])


def test_configuration_rejects_unknown_commands():
    with pytest.raises(ValueError):
        ActionConfiguration(commands={"default": ["dance"]})


def test_controllers_give_states_scripts_and_players():
    game = GameConfiguration(one_versus_one, controllers=[Agent(), AttackNearest(interval_seconds=0.5)])
    # Agent states come from ActionConfiguration; AttackNearest fires at will and manoeuvres.
    assert unit_states(game, (2, 1)) == [2, 1, 2, 1]
    assert controller_mod_options(game) == {"reinforcement_learning_controllers": "1,attack_nearest,15,1"}
    assert controller_mod_options(GameConfiguration(one_versus_one, [Agent(), Passive()])) == {}
    players = game.players()
    assert [(player.short_name, player.display_name) for player in players] == [
        ("BridgeAI", "Agent"),
        ("NullAI", "AttackNearest"),
    ]
    assert BuiltInArtificialIntelligence("BARb").player("Cortex").display_name == "BARb"


def test_the_environment_needs_a_team_of_agents():
    with pytest.raises(ValueError, match="played by the agents"):
        environment_configuration(one_versus_one, [AttackNearest(), Passive()])
    # The agents may play any team.
    environment_configuration(one_versus_one, [Passive(), Agent()])
    with pytest.raises(ValueError, match="one controller per team"):
        GameConfiguration(one_versus_one, [Agent()])


def test_every_agent_sees_its_own_alliance_as_zero_and_enemy_orders_hidden():
    configuration = environment_configuration(one_versus_one, [Agent(), Agent()])
    state_names = state_feature_names(configuration.observation)
    raw = raw_observation([unit(1, 0, 0.4, 0.5, command="move"), unit(2, 1, 0.6, 0.5, command="attack")])
    for observer, enemy_command in ((1, "attack"), (2, "move")):
        observation = encode_observation(raw, observer, "armpw", configuration, MAP_SIZE)
        enemy = observation["enemy_units_state"][0]
        assert observation["enemy_unit_mask"][0] == 1.0
        assert enemy[state_names.index("allyteam_id_normalized")] == pytest.approx(1.0)
        assert enemy[state_names.index("command_none")] == 1.0
        assert enemy[state_names.index(f"command_{enemy_command}")] == 0.0
        assert observation["self_state"][state_names.index("allyteam_id_normalized")] == 0.0
    assert relative_allyteams([0, 1, 1, 2], 1) == {1: 0, 0: 1, 2: 2}


def test_allied_teams_share_an_alliance_and_its_reward():
    scenario = ScenarioConfiguration(
        teams=[
            TeamConfiguration(units={"armpw": 1}, allyteam=0),
            TeamConfiguration(units={"armpw": 1}, allyteam=0),
            TeamConfiguration(units={"armpw": 2}),
        ],
        full_vision=True,
    )
    assert (scenario.allyteams, scenario.number_of_allyteams, scenario.units_per_allyteam()) == ([0, 0, 1], 2, [2, 2])
    controllers: list[Controller] = [Agent(), AttackNearest(), DoNothing()]
    observation = environment_configuration(scenario, controllers).observation
    assert (observation.maximum_ally_units, observation.maximum_enemy_units) == (1, 2)
    spawns = spawn_positions(scenario, np.random.default_rng(0))
    assert [spawn["team"] for spawn in spawns] == [0, 1, 2, 2]
    # Both teams of alliance 0 spawn in its band, the west half of the map.
    assert spawns[0]["x"] < 0.5 and spawns[1]["x"] < 0.5 and spawns[2]["x"] > 0.5
    before = raw_observation([unit(1, 0, 0.4, 0.5), unit(2, 1, 0.4, 0.6), unit(3, 2, 0.6, 0.5)])
    after = raw_observation([unit(1, 0, 0.4, 0.5), unit(2, 1, 0.4, 0.6, 185.0)])
    configuration = environment_configuration(scenario, controllers)
    reward = team_reward(before, after, 370.0, 740.0, 1, configuration, ally_teams={0, 1})
    assert reward == pytest.approx(370 / 370 - 185 / 740 + 0.5 + 1.0)


def test_self_play_gives_one_agent_per_unit_of_each_agent_team():
    environment = ReinforcementLearningEnvironment(environment_configuration(five_versus_five, [Agent(), Agent()]))
    assert environment.possible_agents[:2] == ["team0_unit_0", "team0_unit_1"]
    assert environment.possible_agents[5:7] == ["team1_unit_0", "team1_unit_1"]
    players = environment._players(port=1234)
    # The BridgeAI talks to Python for both agent teams; the second one runs NullAI, the gadget gives its orders.
    assert [(player.short_name, player.display_name) for player in players] == [
        ("BridgeAI", "Agent"),
        ("NullAI", "Agent"),
    ]


def test_orders_and_visibility_come_from_the_raw_observation():
    raw = {"units": [unit(1, 0, 0.5, 0.5), unit(2, 1, 0.9, 0.5)], "commands": "1,move,0.250000,0.750000;2,none,,"}
    merge_commands(raw)
    assert (raw["units"][0]["command"], raw["units"][0]["target_x"]) == ("move", 0.25)
    assert (raw["units"][1]["command"], raw["units"][1]["target_x"]) == ("none", None)
    raw["unit_types"] = {"armpw": {"sight": 1000.0}}
    grid = visibility(raw, {0}, (4000.0, 4000.0), (4, 4))
    # Sight 1000 around (2000, 2000): the four central cells, not the corners.
    assert grid[1:3, 1:3].all() and not grid[0, 0] and not grid[3, 3]


def test_observation_counts_left_unset_follow_the_scenario():
    assert NUMBER_OF_ARMOR_TYPES == 15
    one = environment_configuration(one_versus_one).observation
    assert (one.maximum_ally_units, one.maximum_enemy_units, one.maximum_units_per_enemy_allyteam) == (0, 1, 1)
    five = environment_configuration(five_versus_five).observation
    assert (five.maximum_ally_units, five.maximum_enemy_units, five.maximum_units_per_enemy_allyteam) == (4, 5, 5)


def test_one_observation_configuration_can_serve_several_scenarios():
    shared = ObservationConfiguration(maximum_weapons_per_unit=1)
    environment_configuration(one_versus_one, observation=shared)
    assert shared.maximum_enemy_units is None
    five = environment_configuration(five_versus_five, observation=shared).observation
    assert (five.maximum_enemy_units, five.maximum_weapons_per_unit) == (5, 1)


def test_chassis_features_do_not_depend_on_the_unit_types_of_the_scenario():
    # No unit type one-hot: the weights trained on Pawns fit a scenario with other units.
    pawns_only = chassis_feature_names(environment_configuration(one_versus_one).observation)
    combined_arms = chassis_feature_names(environment_configuration(combined_arms_arena).observation)
    assert pawns_only == combined_arms
    assert not any(name.startswith("type_") for name in pawns_only)


def test_the_side_that_loses_its_commander_loses_whatever_it_has_left():
    terminal_only = RewardWeights(damage_dealt=0.0, damage_received=0.0, kill=0.0)
    configuration = environment_configuration(combined_arms_commander_arena, [Agent(), Agent()], rewards=terminal_only)
    commander, enemy_commander = unit(1, 0, 0.1, 0.5, health=3700.0), unit(2, 1, 0.9, 0.5, health=3700.0)
    commander["unit"] = enemy_commander["unit"] = "armcom"
    pawns = [unit(3, 0, 0.2, 0.5), unit(4, 1, 0.8, 0.5)]
    before = raw_observation([commander, enemy_commander, *pawns])
    after = raw_observation([commander, *pawns])  # the enemy commander died, an enemy Pawn is left
    victory = team_reward(before, after, 4070.0, 4070.0, 2, configuration, ally_teams={0})
    defeat = team_reward(before, after, 4070.0, 4070.0, 2, configuration, ally_teams={1})
    assert (victory, defeat) == (configuration.rewards.victory, configuration.rewards.defeat)
    scenario = configuration.game.scenario
    assert side_defeated(after["units"], {1}, scenario) and not side_defeated(after["units"], {0}, scenario)
    # Without the option, a side with units left has not lost.
    assert not side_defeated(after["units"], {1}, replace(scenario, commander_death_ends_game=False))


def _environment_at_step(configuration, first_raw, agent_unit_ids, monkeypatch, next_raw):
    """The environment in the middle of an episode, without an engine: its next step receives ``next_raw``."""
    environment = ReinforcementLearningEnvironment(configuration)
    environment.agents = list(environment.possible_agents)
    environment._agent_unit_ids = agent_unit_ids
    environment._previous = first_raw
    environment._initial = {0: (1.0, 1.0, 1), 1: (1.0, 1.0, 1)}
    monkeypatch.setattr(environment, "_send", lambda message: None)
    monkeypatch.setattr(environment, "_receive_observation", lambda: next_raw)
    monkeypatch.setattr(environment, "_observations", lambda raw, agents: dict.fromkeys(agents, "observation"))
    return environment


def test_a_whole_team_wins_or_loses_together_also_its_dead_units(monkeypatch):
    terminal_only = RewardWeights(damage_dealt=0.0, damage_received=0.0, kill=0.0)
    configuration = environment_configuration(combined_arms_commander_arena, [Agent(), Agent()], rewards=terminal_only)
    commanders = [unit(1, 0, 0.1, 0.5, health=3700.0), unit(2, 1, 0.9, 0.5, health=3700.0)]
    commanders[0]["unit"] = commanders[1]["unit"] = "armcom"
    pawns = [unit(3 + team, team, 0.5, 0.5) for team in (0, 1)]
    start = raw_observation([*commanders, *pawns])
    # team0_unit_0 and team1_unit_0 are the commanders; the other agents have the Pawns or spare identifiers.
    identifiers = {}
    environment = ReinforcementLearningEnvironment(configuration)
    for agent in environment.possible_agents:
        team, rank = int(agent[4]), int(agent.rsplit("_", 1)[1])
        identifiers[agent] = team + 1 if rank == 0 else 3 + team if rank == 1 else 100 + 100 * team + rank
    survivors = [agent for agent, identifier in identifiers.items() if identifier < 100]

    # A first step: the units without a real identifier are dead, the game goes on.
    environment = _environment_at_step(configuration, start, identifiers, monkeypatch, raw_observation(start["units"]))
    observations, rewards, terminations, truncations, informations = environment.step({})
    assert set(environment.agents) == set(survivors) == set(observations) == set(informations)
    assert set(rewards) == set(environment.possible_agents) and not any(rewards.values())
    assert not any(terminations.values()) and not any(truncations.values())
    # Those dead can be observed, for an adapter that ends them at once: the environment's own observations of the
    # current state (a dead unit's: test_dead_agent_gets_an_empty_observation_and_masks_follow_the_configuration).
    dead = sorted(set(environment.possible_agents) - set(survivors))
    assert environment.final_observations(dead) == dict.fromkeys(dead, "observation")

    # The enemy commander dies: every agent has its team's reward and the end of the episode, also the dead ones.
    end = raw_observation([commanders[0], *pawns])
    monkeypatch.setattr(environment, "_receive_observation", lambda: end)
    observations, rewards, terminations, truncations, _ = environment.step({})
    assert environment.agents == []
    assert set(observations) == set(environment.possible_agents) and all(terminations.values())
    assert not any(truncations.values())
    for agent, reward in rewards.items():
        assert reward == (terminal_only.victory if agent.startswith("team0") else terminal_only.defeat)


@pytest.mark.parametrize("ends", [False, True])
def test_the_time_limit_cuts_the_game_or_ends_it(ends, monkeypatch):
    terminal_only = RewardWeights(damage_dealt=0.0, damage_received=0.0, kill=0.0, victory=1.0, defeat=-1.0)
    configuration = replace(environment_configuration(), rewards=terminal_only, time_limit_ends_game=ends)
    environment = ReinforcementLearningEnvironment(configuration)
    identifiers = {agent: 1 + rank for rank, agent in enumerate(environment.possible_agents)}
    units = [unit(number, int(agent[4]), 0.5, 0.5) for agent, number in identifiers.items()]
    # An enemy each game needs, whoever plays it.
    units += [unit(1000 + team, team, 0.9, 0.5) for team in range(len(configuration.game.scenario.teams))]
    start = raw_observation(units)
    end = {**raw_observation(units), "episode_frame": 900}
    environment = _environment_at_step(configuration, start, identifiers, monkeypatch, end)
    environment._maximum_game_frames = 900  # this game's, shorter than the scenario's
    _, rewards, terminations, truncations, _ = environment.step({})
    assert environment.agents == [] and not any(rewards.values())
    assert set(terminations.values()) == {ends} and set(truncations.values()) == {not ends}


def test_the_time_limit_is_drawn_for_each_game():
    drawn = replace(one_versus_one, maximum_game_minutes=(6.0, 12.0))
    random = np.random.default_rng(0)
    frames = [drawn.draw_maximum_game_frames(random) for _ in range(500)]
    assert 6 * 1800 <= min(frames) < 6.2 * 1800 and 11.8 * 1800 < max(frames) <= 12 * 1800
    assert drawn.maximum_game_frames == 12 * 1800
    assert replace(drawn, maximum_game_minutes=2.0).draw_maximum_game_frames(random) == 3600
    with pytest.raises(ValueError, match="shortest, longest"):
        replace(drawn, maximum_game_minutes=(12.0, 6.0))


def test_the_defeat_is_paid_once_to_an_alliance_out_of_a_game_that_goes_on():
    terminal_only = RewardWeights(damage_dealt=0.0, damage_received=0.0, kill=0.0)
    configuration = environment_configuration(rewards=terminal_only)
    fighting = raw_observation([unit(2, 1, 0.5, 0.5), unit(3, 1, 0.6, 0.5)])
    reward = team_reward(fighting, fighting, 740.0, 370.0, 2, configuration, ally_teams={0})
    assert reward == 0.0


def test_commander_death_ends_game_needs_a_commander_in_every_alliance():
    with pytest.raises(ValueError, match="commander in every alliance"):
        replace(five_versus_five, commander_death_ends_game=True)


def test_the_commander_arena_spawns_each_side_anywhere_in_its_half():
    scenario = combined_arms_commander_arena
    west, east = scenario.spawn_zone(0), scenario.spawn_zone(1)
    assert west.x_maximum == pytest.approx(0.5) and east.x_minimum == pytest.approx(0.5)
    assert west.z_maximum - west.z_minimum > 0.9


def test_mobile_and_building_units_are_separated():
    configuration = environment_configuration(
        observation=ObservationConfiguration(maximum_ally_units=2, maximum_enemy_units=2, maximum_ally_buildings=2)
    )
    raw = {
        "episode": 0,
        "episode_frame": 0,
        "frames_since_previous_decision": 32,
        "units": [
            {**unit(1, 0, 0.5, 0.5), "unit": "armpw"},  # observer (mobile)
            {**unit(2, 0, 0.4, 0.5), "unit": "factory"},  # ally building
            {**unit(3, 0, 0.45, 0.5), "unit": "armpw"},  # ally mobile unit
        ],
        "unit_types": {
            "armpw": {
                "speed": 87.0,
                "weapon_range": 180.0,
                "sight": 429.0,
                "maximum_health": 370.0,
                "armor_type": 0,
                "can_move": 1,
                "weapons": [
                    {"range": 180.0, "reload": 2.0, "aoe": 12.0, "paralyzed": 0, "damage_per_type": [50.0, 50.0, 50.0]}
                ],
            },
            "factory": {
                "speed": 0.0,
                "weapon_range": 0.0,
                "sight": 300.0,
                "maximum_health": 5000.0,
                "armor_type": 0,
                "can_move": 0,
                "weapons": [],
            },
        },
        "late_actions": 0,
    }

    observation = encode_observation(raw, 1, "armpw", configuration, MAP_SIZE)

    # One ally mobile unit (unit 3), one ally building (unit 2), no enemies.
    assert observation["ally_unit_mask"].tolist()[:2] == [1.0, 0.0]
    assert observation["ally_building_mask"].tolist()[:2] == [1.0, 0.0]
    assert not observation["enemy_unit_mask"].any()


def test_game_extension_depends_on_the_pinned_game(tmp_path: Path):
    assert write_game_extension(tmp_path) == extension_game_name()
    archive = next((tmp_path / "games").iterdir())
    assert GAME_VERSION in (archive / "modinfo.lua").read_text()
    assert (archive / "luarules" / "gadgets" / "reinforcement_learning_scenario.lua").exists()


def pawns(per_team: int) -> ScenarioConfiguration:
    """A flat arena with ``per_team`` Pawns on each side, anywhere in their halves."""
    army = {units.armada.bot.t1.pawn: per_team}
    return replace(
        one_versus_one,
        teams=[replace(team, units=dict(army), spawn_zone=None, spawn_depth=1.0) for team in one_versus_one.teams],
    )


def test_a_reset_that_does_not_create_every_unit_is_an_error(monkeypatch):
    environment = ReinforcementLearningEnvironment(environment_configuration(one_versus_one))
    environment._process = object()
    environment.run_directory = Path("run")
    monkeypatch.setattr(environment, "_send", lambda message: None)
    for spawned_units in ("", "7", "7,-1"):
        monkeypatch.setattr(environment, "_receive_observation", lambda: {"spawned_units": spawned_units})  # noqa: B023
        with pytest.raises(RuntimeError, match="units"):
            environment.reset(seed=0)
    environment._process = None


@pytest.mark.parametrize(
    ("engine", "games_played", "restarted"),
    [
        (EngineConfiguration(games_before_engine_restart=3), 2, False),
        (EngineConfiguration(games_before_engine_restart=3), 3, True),
        (EngineConfiguration(games_before_engine_restart=None), 1_000_000, False),
        (EngineConfiguration(games_before_engine_restart=3, graphics=GraphicsConfiguration(show=True)), 3, False),
    ],
)
def test_an_engine_is_replaced_after_its_games_unless_it_has_a_window(engine, games_played, restarted, monkeypatch):
    environment = ReinforcementLearningEnvironment(environment_configuration(engine=engine))
    killed = []
    closed = []

    class Engine:
        kill = staticmethod(lambda: killed.append(True))

    environment._process = Engine()
    environment._games_on_this_engine = games_played
    monkeypatch.setattr(environment, "close", lambda: closed.append(True))
    environment._restart_engine_if_due()
    assert bool(killed) == restarted
    assert bool(closed) == restarted


def test_games_before_engine_restart_must_be_positive():
    with pytest.raises(ValueError, match="games_before_engine_restart"):
        EngineConfiguration(games_before_engine_restart=0)


@pytest.mark.engine
def test_a_large_army_is_created_where_python_asks_and_takes_its_orders():
    # 200 units: more than the 79 Pawns of the former 2048 characters of the BridgeAI.
    configuration = environment_configuration(pawns(100), [Agent(), Agent()])
    with ReinforcementLearningEnvironment(configuration) as environment:
        sent = []
        send = environment._send
        environment._send = lambda message: (sent.append(message), send(message))[1]
        observations, _ = environment.reset(seed=0)
        assert len(observations) == 200
        raw = environment._previous
        units_by_id = {unit["id"]: unit for unit in raw["units"]}
        spawns = sent[-1]["spawns"]
        by_team = {team: [spawn for spawn in spawns if spawn["team"] == team] for team in (0, 1)}
        for agent, unit_id in environment._agent_unit_ids.items():
            team = environment.agent_teams[environment.possible_agents.index(agent)]
            spawn = by_team[team][int(agent.rsplit("_", 1)[1])]
            assert units_by_id[unit_id]["x"] == pytest.approx(spawn["x"], abs=0.01)
            assert units_by_id[unit_id]["z"] == pytest.approx(spawn["z"], abs=0.01)
        environment.step(
            {
                agent: {"command": COMMANDS.index("move"), "target": np.array([0.5, 0.5], np.float32)}
                for agent in environment.agents
            }
        )
        orders = environment._previous["units"]
        assert len(orders) == 200
        # Not all: a Pawn that starts near the point has already arrived, and attacks an enemy in contact.
        assert sum(unit["command"] == "move" for unit in orders) >= 180
        environment._process.kill()


@pytest.mark.engine
def test_an_environment_goes_on_playing_on_a_fresh_engine():
    configuration = environment_configuration(
        replace(one_versus_one, maximum_game_minutes=0.1), engine=EngineConfiguration(games_before_engine_restart=2)
    )
    with ReinforcementLearningEnvironment(configuration) as environment:
        environment.reset(seed=0)
        first_engine = environment._process.pid
        environment.reset()
        assert environment._process.pid == first_engine
        observations, _ = environment.reset()
        assert environment._process.pid != first_engine
        assert environment._games_on_this_engine == 1
        assert set(observations) == set(environment.possible_agents)
        environment.step(
            {
                agent: {"command": COMMANDS.index("continue"), "target": np.zeros(2, np.float32)}
                for agent in environment.agents
            }
        )
        environment._process.kill()


@pytest.mark.engine
def test_attacking_the_nearest_enemy_beats_a_passive_opponent():
    configuration = environment_configuration(replace(five_versus_five, maximum_game_minutes=0.75))
    state_names = state_feature_names(configuration.observation)
    x_idx, z_idx = state_names.index("x"), state_names.index("z")
    with ReinforcementLearningEnvironment(configuration) as environment:
        observations, _ = environment.reset(seed=0)
        assert set(observations) == set(environment.possible_agents)
        assert all(environment.observation_space(agent).contains(observations[agent]) for agent in observations)
        informations = {}
        while environment.agents:
            actions = {}
            for agent in environment.agents:
                enemy_state = observations[agent]["enemy_units_state"]
                enemy_mask = observations[agent]["enemy_unit_mask"]
                enemy_idx = next((i for i in range(len(enemy_mask)) if enemy_mask[i] > 0), None)
                if enemy_idx is not None:
                    target = enemy_state[enemy_idx, [x_idx, z_idx]].astype(np.float32)
                    actions[agent] = {"command": COMMANDS.index("attack"), "target": target}
                else:
                    actions[agent] = {"command": COMMANDS.index("continue"), "target": np.zeros(2, np.float32)}
            observations, _, _, _, informations = environment.step(actions)
        assert next(iter(informations.values()))["enemies_alive"] == 0


@pytest.mark.engine
def test_a_reset_right_after_a_reset_starts_a_new_episode():
    # RLlib resets again without any step in between (evaluation's force_reset); the BridgeAI used to ignore the
    # second reset and answer it with a decision observation that has no spawned units.
    configuration = environment_configuration(five_versus_five)
    with ReinforcementLearningEnvironment(configuration) as environment:
        environment.reset(seed=0)
        first_units = set(environment._agent_unit_ids.values())
        observations, _ = environment.reset()
        assert set(observations) == set(environment.possible_agents)
        assert set(environment._agent_unit_ids.values()).isdisjoint(first_units)
        environment.step(
            {
                agent: {"command": COMMANDS.index("continue"), "target": np.zeros(2, np.float32)}
                for agent in environment.agents
            }
        )


@pytest.mark.engine
def test_the_drawn_number_of_opponents_is_spawned_for_each_episode():
    configuration = environment_configuration(five_versus_one_to_five_arena, [Agent(), AttackNearest()])
    with ReinforcementLearningEnvironment(configuration) as environment:
        opponents = set()
        for seed in range(6):
            observations, informations = environment.reset(seed=seed)
            assert set(observations) == set(environment.possible_agents)  # always the 5 agents
            enemies = next(iter(informations.values()))["enemies_alive"]
            assert enemies == int(next(iter(observations.values()))["enemy_unit_mask"].sum())
            opponents.add(enemies)
        assert opponents <= {1, 2, 3, 4, 5} and len(opponents) > 1
