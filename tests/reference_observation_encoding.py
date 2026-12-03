"""The observation encoded unit by unit, as encode_observation did until 2026-12-04: the reference of the encoding by
tables that replaced it (test_observation_encoding.py). Never to be changed."""

import numpy as np

from beyond_all_reason_environment.reinforcement_learning_environment import (
    COMMANDS,
    _chassis_features,
    _context_features,
    _counts,
    _drawn,
    _groups,
    _hidden_orders,
    _is_critic,
    _mask_key,
    _self_prefix,
    _shapes,
    _state_features,
    _unit_weapons,
    critic_state_feature_names,
    relative_allyteams,
    state_feature_names,
)
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
    ObservationConfiguration,
    ReinforcementLearningEnvironmentConfiguration,
)
from beyond_all_reason_environment.units import COMMANDERS


def encode_observation_unit_by_unit(
    raw: dict,
    unit_id: int,
    unit_name: str,
    configuration: ReinforcementLearningEnvironmentConfiguration,
    map_size: tuple[float, float],
    allyteams: list[int] | None = None,
    observation_configuration: ObservationConfiguration | None = None,
) -> dict[str, np.ndarray]:
    """Observation of the agent whose unit is unit_id; zeros (and empty masks) when the unit is dead.

    ``allyteams`` gives the alliance of each team (default: the scenario's). Allies are the units of the agent's
    alliance, enemies those of the other alliances, whose current orders are hidden. ``observation_configuration``:
    what the agent sees (default: the environment's, configuration.observation). The keys: _groups.
    """
    if allyteams is None:
        allyteams = configuration.game.scenario.allyteams
    seeing = observation_configuration or configuration.observation
    n_allyteams = len(set(allyteams))
    n_enemy_allyteams = max(n_allyteams - 1, 1)
    if seeing.version >= 3 and n_allyteams - 1 > seeing.maximum_enemy_alliances:
        raise ValueError(
            f"{n_allyteams - 1} enemy alliances, more than maximum_enemy_alliances ({seeing.maximum_enemy_alliances})"
        )
    observation = {key: np.zeros(shape, dtype=np.float32) for key, shape in _shapes(seeing, n_allyteams).items()}
    observation["command_mask"][:] = [
        float(command in configuration.action.allowed_commands(unit_name)) for command in COMMANDS
    ]

    units = {u["id"]: u for u in raw["units"]}
    unit_types_data: dict = raw.get("unit_types") or {}
    observer = units.get(unit_id)
    if observer is None:
        return observation

    # Alliances relative to the observer: 0 for its own, 1.. for the enemy alliances.
    relative = relative_allyteams(allyteams, allyteams[observer["team"]])

    def relative_allyteam(u: dict) -> int:
        return relative[allyteams[u["team"]]]

    def is_vital(u: dict) -> bool:
        """Its alliance loses once it has none left (side_defeated)."""
        return configuration.game.scenario.commander_death_ends_game and u["unit"] in COMMANDERS

    def seen(u: dict) -> dict:
        return u if relative_allyteam(u) == 0 else _hidden_orders(u)

    self_prefix = _self_prefix(seeing)
    observer_type = unit_types_data.get(unit_name, {})
    observation[f"{self_prefix}_chassis"][:] = _chassis_features(observer, observer_type, seeing, is_vital(observer))
    observation[f"{self_prefix}_state"][:] = _state_features(observer, observer, configuration, map_size, seeing, 0.0)
    observation[f"{self_prefix}_weapons"], observation[f"{self_prefix}_weapon_mask"] = _unit_weapons(
        observer_type, seeing, configuration
    )
    observation["context"][:] = _context_features(
        raw["episode_frame"],
        raw.get("frames_since_previous_decision", 0),
        configuration,
        map_size,
    )

    size_x, size_z = map_size

    def dist_sq(u: dict) -> float:
        return ((u["x"] - observer["x"]) * size_x) ** 2 + ((u["z"] - observer["z"]) * size_z) ** 2

    def is_mobile(u: dict) -> bool:
        return bool(unit_types_data.get(u["unit"], {}).get("can_move", 1))

    def units_and_buildings(entities: list[dict]) -> tuple[list[dict], list[dict]]:
        """Its units and its buildings, each nearest first."""
        return (
            sorted([u for u in entities if is_mobile(u)], key=dist_sq),
            sorted([u for u in entities if not is_mobile(u)], key=dist_sq),
        )

    allies = units_and_buildings([u for u in raw["units"] if u["id"] != unit_id and relative_allyteam(u) == 0])
    enemies = [u for u in raw["units"] if relative_allyteam(u) != 0]
    enemy_alliances = {
        t: units_and_buildings([u for u in enemies if relative_allyteam(u) == t]) for t in range(1, n_allyteams)
    }
    # The entities of each group, before truncation: (units, buildings).
    if seeing.version <= 2:
        members = {
            "ally": allies,
            "enemy": units_and_buildings(enemies),
            "allyteam0": ([observer, *allies[0]], allies[1]),  # the unit itself in row 0
            **{f"allyteam{t}": enemy_alliances[t] for t in range(1, n_allyteams)},
        }
    else:
        # The critic sees from no unit: each alliance whole, in the order of the unit numbers.
        def by_identifier(entities: list[dict]) -> tuple[list[dict], list[dict]]:
            return (
                sorted([u for u in entities if is_mobile(u)], key=lambda u: u["id"]),
                sorted([u for u in entities if not is_mobile(u)], key=lambda u: u["id"]),
            )

        members = {
            "actor_ally_alliance": allies,
            **{f"actor_enemy_alliance_{t}": enemy_alliances[t] for t in range(1, n_allyteams)},
            "critic_ally_alliance": by_identifier([u for u in raw["units"] if relative_allyteam(u) == 0]),
            **{
                f"critic_enemy_alliance_{t}": by_identifier([u for u in enemies if relative_allyteam(u) == t])
                for t in range(1, n_allyteams)
            },
        }
    # The absolute alliance of each relative one: the seed of the critic's draws.
    absolute = {relative_number: allyteam for allyteam, relative_number in relative.items()}
    critic_relative_state = [
        index
        for index, name in enumerate(state_feature_names(seeing))
        if name not in critic_state_feature_names(seeing)
    ]

    for group, (rows_of_units, rows_of_buildings) in _groups(seeing, n_allyteams).items():
        if group not in members:  # an enemy alliance slot of no alliance: empty
            continue
        drawn = seeing.version >= 3 and _is_critic(group)
        for kind, entities, rows in zip(("units", "buildings"), members[group], (rows_of_units, rows_of_buildings)):
            prefix = f"{group}_{kind}"
            if drawn:
                alliance = 0 if group == "critic_ally_alliance" else int(group.rsplit("_", 1)[1])
                kept = _drawn(entities, rows, is_vital, (raw["episode"], raw["episode_frame"], absolute[alliance], kind))
            else:
                kept = entities[:rows]
            for row, entity in enumerate(kept):
                entity_type = unit_types_data.get(entity["unit"], {})
                at_norm = relative_allyteam(entity) / n_enemy_allyteams
                observation[f"{prefix}_chassis"][row] = _chassis_features(entity, entity_type, seeing, is_vital(entity))
                state = _state_features(seen(entity), observer, configuration, map_size, seeing, at_norm)
                if drawn:  # no observer: the features relative to the unit go
                    state = [value for index, value in enumerate(state) if index not in critic_relative_state]
                observation[f"{prefix}_state"][row] = state
                observation[_mask_key(group, kind)][row] = 1.0
                observation[f"{prefix}_weapons"][row], observation[f"{prefix}_weapon_mask"][row] = _unit_weapons(
                    entity_type, seeing, configuration
                )
        if seeing.version >= 3:
            observation[f"{group}_counts"][:] = _counts(*members[group], is_vital)

    return observation
