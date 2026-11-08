"""A fixed game state seen by an agent: the input of the frozen observation outputs (test_observation_versions.py)."""

from beyond_all_reason_environment.controllers import Agent, AttackNearest, DoNothing
from beyond_all_reason_environment.game import GameConfiguration
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
    ObservationConfiguration,
    ReinforcementLearningEnvironmentConfiguration,
)
from beyond_all_reason_environment.scenario import ScenarioConfiguration, TeamConfiguration

MAP_SIZE = (6144.0, 4096.0)
OBSERVER = 1

# Three alliances: the agents (team 0) with an allied team (1), and two enemy alliances (teams 2 and 3).
SCENARIO = ScenarioConfiguration(
    teams=[
        TeamConfiguration(units={"armpw": 2, "armstump": 1}, allyteam=0),
        TeamConfiguration(units={"armpw": 1}, allyteam=0),
        TeamConfiguration(units={"armpw": 2, "armllt": 1}, allyteam=1),
        TeamConfiguration(units={"armstump": 1}, allyteam=2),
    ],
    full_vision=True,
)


def configuration() -> ReinforcementLearningEnvironmentConfiguration:
    return ReinforcementLearningEnvironmentConfiguration(
        game=GameConfiguration(SCENARIO, [Agent(), AttackNearest(), DoNothing(), DoNothing()]),
        observation=ObservationConfiguration(
            maximum_ally_units=3,
            maximum_enemy_units=4,
            maximum_ally_buildings=1,
            maximum_enemy_buildings=2,
            maximum_weapons_per_unit=2,
            maximum_buildings_per_enemy_allyteam=1,
        ),
    )


def _unit(identifier, team, name, x, z, health, maximum_health, velocity=(0.0, 0.0), command="none", target=None):
    return {
        "id": identifier,
        "team": team,
        "unit": name,
        "x": x,
        "z": z,
        "velocity_x": velocity[0],
        "velocity_z": velocity[1],
        "health": health,
        "maximum_health": maximum_health,
        "command": command,
        "target_x": None if target is None else target[0],
        "target_z": None if target is None else target[1],
    }


RAW = {
    "episode": 3,
    "episode_frame": 640,
    "frames_since_previous_decision": 32,
    "late_actions": 0,
    "units": [
        _unit(1, 0, "armpw", 0.30, 0.50, 300.0, 370.0, (1.5, -0.5), "move", (0.6, 0.4)),
        _unit(2, 0, "armpw", 0.32, 0.55, 370.0, 370.0, (0.0, 1.0), "fight", (0.7, 0.5)),
        _unit(3, 0, "armstump", 0.25, 0.45, 1500.0, 1900.0, (2.0, 0.0), "attack", (0.65, 0.52)),
        _unit(4, 1, "armpw", 0.28, 0.60, 100.0, 370.0, command="stop"),
        _unit(5, 2, "armpw", 0.60, 0.40, 370.0, 370.0, (-1.0, 0.2), "fight", (0.3, 0.5)),
        _unit(6, 2, "armpw", 0.70, 0.45, 250.0, 370.0),
        _unit(7, 2, "armllt", 0.75, 0.50, 600.0, 680.0),
        _unit(8, 3, "armstump", 0.50, 0.90, 1900.0, 1900.0, (0.0, -2.0), "move", (0.5, 0.5)),
    ],
    "unit_types": {
        "armpw": {
            "speed": 87.0,
            "weapon_range": 180.0,
            "sight": 429.0,
            "maximum_health": 370.0,
            "armor_type": 2,
            "can_move": 1,
            "weapons": [
                {"range": 180.0, "reload": 0.4, "aoe": 8.0, "paralyzed": 0, "damage_per_type": [9.0, 9.0, 3.0]}
            ],
        },
        "armstump": {
            "speed": 63.0,
            "weapon_range": 340.0,
            "sight": 400.0,
            "maximum_health": 1900.0,
            "armor_type": 3,
            "can_move": 1,
            "weapons": [
                {
                    "range": 340.0,
                    "reload": 1.6,
                    "aoe": 32.0,
                    "paralyzed": 0,
                    "damage_per_type": [90.0, 30.0, 90.0, 120.0],
                },
                {"range": 300.0, "reload": 2.5, "aoe": 0.0, "paralyzed": 1, "damage_per_type": [400.0]},
                {"range": 100.0, "reload": 1.0, "aoe": 0.0, "paralyzed": 0, "damage_per_type": [1.0]},
            ],
        },
        "armllt": {
            "speed": 0.0,
            "weapon_range": 430.0,
            "sight": 500.0,
            "maximum_health": 680.0,
            "armor_type": 5,
            "can_move": 0,
            "weapons": [{"range": 430.0, "reload": 0.6, "aoe": 4.0, "paralyzed": 0, "damage_per_type": [75.0] * 15}],
        },
    },
}
