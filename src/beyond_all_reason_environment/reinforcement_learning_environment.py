"""Reinforcement learning environment: a fight between alliances of teams, one agent per unit of every team played
by Agent().

Several agent teams make self-play; allies may be scripted teams. Everything an agent receives is seen from its own
alliance: allies, enemies, alliance numbers (0 for its own), visibility and reward.

The game is divided into three dimensions: resource gathering, production, and combat. The agents play the combat only:
the income and the factories are the scenario's (production.py).

Units built during the game: a unit that leaves a factory is a new agent of its team, named by the next number
(team0_unit_0, team0_unit_1...), as many as there are units in the episode: possible_agents holds the units placed only.
The agent appears at that step, with its first observation and no reward. An agent whose unit is dead does not come
back. A unit being built is not seen, and the factories are buildings of the observation, played by no agent.
A unit captured is lost for its agent, as if it had died, and is a new agent in its new team.

The interface follows PettingZoo's parallel API (reset, step, close, one dictionary entry per agent) without
depending on it, so any reinforcement learning library can wrap it.

Observation of an agent (dictionary of float32 arrays), described here for version 1. Its version
(ObservationConfiguration.version) chooses the features; a version never changes once a policy was trained on it
(tests/test_observation_versions.py). Each team of agents sees with its own ObservationConfiguration
(Agent(observation=...), else the environment's): a policy plays with the observation it was trained on.
Version 3 renames the keys, actor_* and critic_* (context, command_mask and terrain shared), gives each enemy alliance
its own lists and adds the counts: see _groups and _shapes. Version 4 adds the length of the game to the context.
    Hierarchical structure: three levels of attention.
    Level 1 — per entity: chassis (static) + state (dynamic) + weapons → entity token.
    Level 2 — per category: entity tokens → category token (5 categories).
    Level 3 — global: all category tokens + context + terrain → action.

    Self (category 0):
        self_chassis           chassis features of the agent's own unit (max health, armor type
                               one-hot, normalized speed/range/sight, can_move)
        self_state             dynamic state features (position, current health, velocity, command, target,
                               allyteam_id_normalized until version 2)
        self_weapons           (maximum_weapons_per_unit, n_weapon) — per-weapon features; padded with zeros
        self_weapon_mask       1 for real slots, 0 for padding; shape (maximum_weapons_per_unit,)

    Ally units (category 1):
        ally_units_chassis     (maximum_ally_units, n_chassis)
        ally_units_state       (maximum_ally_units, n_state)
        ally_unit_mask         1 for real rows, 0 for padding
        ally_units_weapons     (maximum_ally_units, maximum_weapons_per_unit, n_weapon)
        ally_units_weapon_mask (maximum_ally_units, maximum_weapons_per_unit)

    Enemy units (category 2) — all enemy alliances combined, nearest first; their current orders are hidden:
        enemy_units_chassis    (maximum_enemy_units, n_chassis)
        enemy_units_state      (maximum_enemy_units, n_state)
        enemy_unit_mask        1 for real rows, 0 for padding
        enemy_units_weapons    (maximum_enemy_units, maximum_weapons_per_unit, n_weapon)
        enemy_units_weapon_mask (maximum_enemy_units, maximum_weapons_per_unit)

    Ally buildings (category 3):
        ally_buildings_chassis     (maximum_ally_buildings, n_chassis)
        ally_buildings_state       (maximum_ally_buildings, n_state)
        ally_building_mask         1 for real rows, 0 for padding
        ally_buildings_weapons     (maximum_ally_buildings, maximum_weapons_per_unit, n_weapon)
        ally_buildings_weapon_mask (maximum_ally_buildings, maximum_weapons_per_unit)

    Enemy buildings (category 4) — all enemy alliances combined, nearest first:
        enemy_buildings_chassis     (maximum_enemy_buildings, n_chassis)
        enemy_buildings_state       (maximum_enemy_buildings, n_state)
        enemy_building_mask         1 for real rows, 0 for padding
        enemy_buildings_weapons     (maximum_enemy_buildings, maximum_weapons_per_unit, n_weapon)
        enemy_buildings_weapon_mask (maximum_enemy_buildings, maximum_weapons_per_unit)

    Level 3 inputs:
        context     global context features sent directly to level 3 (map size, episode time,
                    decision interval ratio); does not depend on which agent is observing
        terrain     (terrain_height, terrain_width, 4) — the full map resampled to a fixed grid;
                    channels: normalised height (raw_elmos/1000), slope squashed to [0,1), water mask,
                    and the visibility of the agent's alliance (1.0 where one of its units sees: within
                    sight range, without terrain occlusion); the first three channels are constant within
                    an episode, the visibility channel is updated every step

    command_mask   1 for commands the unit type may give (ActionConfiguration.commands)

    Centralized critic keys (per alliance, relative to the agent's, for CTDE training only):
        allyteam0_units_chassis    (1 + maximum_ally_units, n_chassis)  — self prepended
        allyteam0_units_state      (1 + maximum_ally_units, n_state)
        allyteam0_unit_mask        (1 + maximum_ally_units,)
        allyteam0_units_weapons    (1 + maximum_ally_units, maximum_weapons_per_unit, n_weapon)
        allyteam0_units_weapon_mask (1 + maximum_ally_units, maximum_weapons_per_unit)
        allyteam0_buildings_chassis (maximum_ally_buildings, n_chassis)
        … (same pattern)
        allyteamN_units_chassis    (maximum_units_per_enemy_allyteam, n_chassis)  — enemy alliance t = 1..N-1
        … (same pattern)

Chassis features (static within an episode for a given unit type on a given map):
    maximum_health_thousands, armor_type one-hot (NUMBER_OF_ARMOR_TYPES),
    speed_x/z, weapon_range_x/z, sight_x/z, can_move.
    No unit type one-hot: a unit is known by what it is (chassis and weapons), so the observation has the same size
    in every scenario, the weights pass from one scenario to another, and an unknown unit is still described.

State features (dynamic per step):
    x, z, relative_x/z, distance, health_fraction, velocity_x/z,
    command one-hot (COMMAND_STATES), has_target, target_x/z, allyteam_id_normalized (versions 1 and 2).

allyteam_id_normalized (versions 1 and 2): relative alliance number / max(n_allyteams - 1, 1).
    0.0 for the agent's own alliance (self and allies), >0 for enemies, up to 1.0 for the last enemy alliance.
    Removed in version 3: a number orders the enemy alliances where they have no order, and the lists per alliance
    tell them apart.

Weapon features per slot: range_x/z, reload_decisions, aoe_fraction, is_paralyzed,
    damage_armor_0 … damage_armor_{NUMBER_OF_ARMOR_TYPES-1} (all in thousands).

Version 2 adds, from the game's categories (BridgeAI):
    chassis  is_aircraft, is_ship, is_hovercraft, is_underwater (submarines), is_amphibious;
    weapons  targets_air, targets_surface, targets_underwater: whether the engine lets the weapon target such units
             (its onlytargetcategory shares a category with one of them; under water, only a water weapon). A
             preference (badtargetcategory) is not seen: a Pawn targets the air too, which it seldom hits.

Positions are fractions of the map in [0, 1]. All other lengths (relative positions, distances,
speeds, ranges, sight, AoE) are divided by DISTANCE_SCALE (a fixed constant in elmos) so the network
sees a stable physical reference frame regardless of map size. Context features give the actual map
dimensions (map_size_x/z_thousands) so the network can relate map fractions to that reference.

Action of an agent: {"command": index in COMMANDS, "target": [x, z] in [0, 1]^2}.
"attack" snaps to the nearest enemy within attack_snap_radius; otherwise it is ignored.

Timing: an agent decides every decision_interval_frames. BridgeAI runs inside the simulation thread and
blocks on Python; the whole simulation pauses while Python computes actions, giving exact frame timing.
"""

import contextlib
import json
import os
import shutil
import socket
import subprocess
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from gymnasium import spaces

from .controllers import DoNothing
from .game import (
    controller_mod_options,
    no_commander_mod_options,
    production_mod_options,
    unit_limit_mod_options,
    team_color_mod_options,
    team_name_mod_options,
    unit_states,
)
from .game_extension import extension_game_name
from .installation import build_bridge_ai
from .match import RUNS_DIRECTORY, start_engine
from .reinforcement_learning_environment_configuration import (
    COMMANDS,
    ObservationConfiguration,
    ReinforcementLearningEnvironmentConfiguration,
)
from .scenario import ScenarioConfiguration, spawn_positions
from .start_script import FRAMES_PER_SECOND, MatchConfiguration
from .units import COMMANDERS

CONNECTION_TIMEOUT_SECONDS = 300
# close(): how long the engine is given to end after a "quit" before it is killed.
QUIT_DELAY_SECONDS = 2

# In the place of its unit's number, for an agent that lost its unit: the number of no unit.
NO_UNIT = -1

COMMAND_STATES = ("none", "move", "fight", "attack", "stop", "other")

# Fixed reference length for normalising all spatial quantities (speeds, ranges, relative distances).
# Using a stable physical constant instead of the variable map size keeps per-unit features consistent
# across maps of different sizes.
DISTANCE_SCALE = 512.0

# Armor types of the pinned game version (installation.GAME_VERSION). The observation space depends on it and is
# built before the engine starts; _start checks it against the count the engine reports.
NUMBER_OF_ARMOR_TYPES = 15

# Version 2 of the observation: what a unit is, and what a weapon can hit, from the game's categories (sent by the
# BridgeAI: VTOL, SHIP, HOVER, UNDERWATER and CANBEUW for a unit, VTOL, SURFACE and UNDERWATER for the targets of a
# weapon mount, its onlytargetcategory). An anti-aircraft weapon targets the air only, a torpedo under water.
DOMAIN_FEATURES = ["is_aircraft", "is_ship", "is_hovercraft", "is_underwater", "is_amphibious"]
TARGET_FEATURES = ["targets_air", "targets_surface", "targets_underwater"]
# Version 3: per group of lists (an alliance, seen by the actor or by the critic), its true size, taken before the
# lists are truncated (the mask's sum gives the truncated one), as log(1 + n): the attention over a list is a weighted
# mean, the same for 1 or 100 identical entities. Key <group>_counts.
COUNT_FEATURES = ["number_of_units", "number_of_buildings", "number_of_vital_units"]


def _drawn(entities: list[dict], rows: int, is_vital, seed: tuple) -> list[dict]:
    """The entities a critic list of ``rows`` rows keeps (version 3): all when they fit; else the vital ones first,
    then the others drawn at random, from ``seed`` (episode, frame, alliance, kind): every unit of an alliance gets
    the same draw, and a game played again the same observations. In their order of ``entities``."""
    if len(entities) <= rows:
        return entities
    vital = [index for index, entity in enumerate(entities) if is_vital(entity)][:rows]
    others = [index for index in range(len(entities)) if index not in set(vital)]
    seed_numbers = [int(value) if isinstance(value, (int, np.integer)) else sum(map(ord, str(value))) for value in seed]
    random = np.random.default_rng(seed_numbers)
    chosen = random.choice(others, size=rows - len(vital), replace=False).tolist() if rows > len(vital) else []
    return [entities[index] for index in sorted([*vital, *chosen])]


def _counts(units: list[dict], buildings: list[dict], is_vital) -> list[float]:
    """COUNT_FEATURES of a group: its units, its buildings, the vital ones among both."""
    vital = sum(1 for entity in (*units, *buildings) if is_vital(entity))
    return [float(np.log1p(number)) for number in (len(units), len(buildings), vital)]


# Versions 1 and 2 only: the entity's alliance as a number (see allyteam_id_normalized above).
TEAM_INDICATOR_FEATURES = ["allyteam_id_normalized"]
# Version 3: whether its alliance loses once it has none left (a commander, with
# scenario.commander_death_ends_game): what the alliance must protect, or destroy at the enemy's.
VITAL_FEATURES = ["is_vital"]
# The categories they come from; the engine must know each one (_start).
CATEGORIES = ("VTOL", "SHIP", "HOVER", "UNDERWATER", "CANBEUW", "SURFACE")

CONTEXT_FEATURES = [
    "map_size_x_thousands",
    "map_size_z_thousands",
    "map_aspect_ratio",
    "episode_time_fraction",
    "decision_interval_ratio",
]
# Version 4: the length of the game, the scale of episode_time_fraction.
DURATION_FEATURES = ["game_duration_ten_minutes"]


def context_feature_names(observation: ObservationConfiguration) -> list[str]:
    return [*CONTEXT_FEATURES, *(DURATION_FEATURES if observation.version >= 4 else [])]


def chassis_feature_names(observation: ObservationConfiguration) -> list[str]:
    """Static features of any entity: health capacity, armor, mobility and scale."""
    return [
        "maximum_health_thousands",
        *(f"armor_type_{i}" for i in range(NUMBER_OF_ARMOR_TYPES)),
        "speed_x",
        "speed_z",
        "weapon_range_x",
        "weapon_range_z",
        "sight_x",
        "sight_z",
        "can_move",
        *(DOMAIN_FEATURES if observation.version >= 2 else []),
        *(VITAL_FEATURES if observation.version >= 3 else []),
    ]


def state_feature_names(observation: ObservationConfiguration) -> list[str]:
    """Dynamic state features of any entity, relative to the observing unit."""
    return [
        "x",
        "z",
        "relative_x",
        "relative_z",
        "distance",
        "health_fraction",
        "velocity_x",
        "velocity_z",
        *(f"command_{name}" for name in COMMAND_STATES),
        "has_target",
        "target_x",
        "target_z",
        *(TEAM_INDICATOR_FEATURES if observation.version <= 2 else []),
    ]


# The state features that need an observing unit: the critic of version 3 has none (critic_state_feature_names).
OBSERVER_RELATIVE_FEATURES = ["relative_x", "relative_z", "distance"]


def critic_state_feature_names(observation: ObservationConfiguration) -> list[str]:
    """The state features of the critic's entities: from version 3, without OBSERVER_RELATIVE_FEATURES."""
    names = state_feature_names(observation)
    if observation.version <= 2:
        return names
    return [name for name in names if name not in OBSERVER_RELATIVE_FEATURES]


def _is_critic(group: str) -> bool:
    return group.startswith(("allyteam", "critic_"))


def weapon_feature_names(observation: ObservationConfiguration) -> list[str]:
    """Feature names for a single weapon slot."""
    return [
        "range_x",
        "range_z",
        "reload_decisions",
        "aoe_fraction",
        "is_paralyzed",
        *(f"damage_armor_{i}" for i in range(NUMBER_OF_ARMOR_TYPES)),
        *(TARGET_FEATURES if observation.version >= 2 else []),
    ]


def _chassis_features(
    unit: dict, unit_type: dict, observation: ObservationConfiguration, is_vital: bool
) -> list[float]:
    armor_t = int(unit_type.get("armor_type", 0))
    speed = unit_type.get("speed", 0.0)
    weapon_range = unit_type.get("weapon_range", 0.0)
    sight = unit_type.get("sight", 0.0)
    return [
        unit_type.get("maximum_health", 1.0) / 1000.0,
        *(float(armor_t == i) for i in range(NUMBER_OF_ARMOR_TYPES)),
        speed / DISTANCE_SCALE,
        speed / DISTANCE_SCALE,
        weapon_range / DISTANCE_SCALE,
        weapon_range / DISTANCE_SCALE,
        sight / DISTANCE_SCALE,
        sight / DISTANCE_SCALE,
        float(unit_type.get("can_move", 1)),
        *(float(unit_type.get(name, 0)) for name in (DOMAIN_FEATURES if observation.version >= 2 else [])),
        *([float(is_vital)] if observation.version >= 3 else []),
    ]


def _state_features(
    unit: dict,
    observer: dict,
    configuration: ReinforcementLearningEnvironmentConfiguration,
    map_size: tuple[float, float],
    observation: ObservationConfiguration,
    allyteam_id_normalized: float = 0.0,
) -> list[float]:
    size_x, size_z = map_size
    rel_x_elmos = (unit["x"] - observer["x"]) * size_x
    rel_z_elmos = (unit["z"] - observer["z"]) * size_z
    interval = configuration.action.decision_interval_frames
    target_x = unit.get("target_x")
    target_z = unit.get("target_z")
    has_target = target_x is not None and target_z is not None
    return [
        unit["x"],
        unit["z"],
        rel_x_elmos / DISTANCE_SCALE,
        rel_z_elmos / DISTANCE_SCALE,
        float(np.hypot(rel_x_elmos, rel_z_elmos) / DISTANCE_SCALE),
        unit["health"] / unit["maximum_health"] if unit["maximum_health"] > 0 else 0.0,
        unit["velocity_x"] * interval / DISTANCE_SCALE,
        unit["velocity_z"] * interval / DISTANCE_SCALE,
        *(float(unit["command"] == name) for name in COMMAND_STATES),
        float(has_target),
        float(target_x) if target_x is not None else 0.0,
        float(target_z) if target_z is not None else 0.0,
        *([allyteam_id_normalized] if observation.version <= 2 else []),
    ]


def _weapon_features(weapon: dict, decision_interval: int, observation: ObservationConfiguration) -> list[float]:
    damage_per_type: list[float] = weapon.get("damage_per_type", [])
    return [
        weapon["range"] / DISTANCE_SCALE,
        weapon["range"] / DISTANCE_SCALE,
        weapon["reload"] * FRAMES_PER_SECOND / decision_interval,
        weapon["aoe"] / DISTANCE_SCALE,
        float(weapon.get("paralyzed", 0)),
        *(
            (float(damage_per_type[i]) / 1000.0 if i < len(damage_per_type) else 0.0)
            for i in range(NUMBER_OF_ARMOR_TYPES)
        ),
        *(float(weapon.get(name, 0)) for name in (TARGET_FEATURES if observation.version >= 2 else [])),
    ]


def _unit_weapons(
    unit_type: dict, observation: ObservationConfiguration, configuration: ReinforcementLearningEnvironmentConfiguration
) -> tuple[np.ndarray, np.ndarray]:
    n_weapon = len(weapon_feature_names(observation))
    max_weapons = observation.maximum_weapons_per_unit
    matrix = np.zeros((max_weapons, n_weapon), dtype=np.float32)
    mask = np.zeros(max_weapons, dtype=np.float32)
    for slot, weapon in enumerate(unit_type.get("weapons", [])[:max_weapons]):
        matrix[slot] = _weapon_features(weapon, configuration.action.decision_interval_frames, observation)
        mask[slot] = 1.0
    return matrix, mask


def _context_features(
    episode_frame: int,
    frames_since_previous_decision: int,
    configuration: ReinforcementLearningEnvironmentConfiguration,
    map_size: tuple[float, float],
    observation: ObservationConfiguration | None = None,
    maximum_game_frames: int | None = None,
) -> list[float]:
    """``observation``: what the agent sees (default: the environment's); ``maximum_game_frames``: the time limit of this
    game (default: the scenario's)."""
    observation = observation or configuration.observation
    maximum_game_frames = maximum_game_frames or configuration.game.scenario.maximum_game_frames
    size_x, size_z = map_size
    return [
        size_x / 1000,
        size_z / 1000,
        size_x / size_z,
        episode_frame / maximum_game_frames,
        frames_since_previous_decision / configuration.action.decision_interval_frames,
        *([maximum_game_frames / (10 * 60 * FRAMES_PER_SECOND)] if observation.version >= 4 else []),
    ]


def relative_allyteams(allyteams: list[int], observer_allyteam: int) -> dict[int, int]:
    """Alliance -> its number seen from ``observer_allyteam``: 0 for its own, 1, 2, ... for the enemy alliances in
    order. Every agent sees itself as alliance 0, so a policy plays any side the same way (self-play)."""
    enemies = sorted(set(allyteams) - {observer_allyteam})
    return {observer_allyteam: 0, **{allyteam: rank + 1 for rank, allyteam in enumerate(enemies)}}


def _hidden_orders(unit: dict) -> dict:
    """An enemy unit as an agent sees it: its current order is not known."""
    return {**unit, "command": "none", "target_x": None, "target_z": None}


def _self_prefix(observation: ObservationConfiguration) -> str:
    return "self" if observation.version <= 2 else "actor_self"


def _groups(observation: ObservationConfiguration, n_allyteams: int) -> dict[str, tuple[int, int]]:
    """Every group of entity lists: its name, and the rows of its unit list and of its building list.

    A group holds two lists, <group>_units and <group>_buildings, each with its _chassis, _state, _weapons,
    _weapon_mask and a mask <group>_unit_mask or <group>_building_mask (1 per filled row).

    Versions 1 and 2: the actor's ally and enemy (every enemy alliance in one list), the critic's allyteam0 (the
    unit itself in row 0, then its allies) and allyteam1 .. allyteam<N-1> (one per enemy alliance).
    Version 3: actor_ally_alliance, actor_enemy_alliance_1 .. _M, critic_ally_alliance (the unit itself in row 0),
    critic_enemy_alliance_1 .. _M, with M = maximum_enemy_alliances slots (those of no alliance stay empty). Each
    actor enemy alliance has its own lists, of maximum_enemy_units and maximum_enemy_buildings rows.
    """
    ally = (observation.maximum_ally_units, observation.maximum_ally_buildings)
    critic_ally = (1 + observation.maximum_ally_units, observation.maximum_ally_buildings)
    enemy = (observation.maximum_enemy_units, observation.maximum_enemy_buildings)
    critic_enemy = (observation.maximum_units_per_enemy_allyteam, observation.maximum_buildings_per_enemy_allyteam)
    if observation.version <= 2:
        return {
            "ally": ally,
            "enemy": enemy,
            "allyteam0": critic_ally,
            **{f"allyteam{t}": critic_enemy for t in range(1, n_allyteams)},
        }
    slots = range(1, observation.maximum_enemy_alliances + 1)
    return {
        "actor_ally_alliance": ally,
        **{f"actor_enemy_alliance_{m}": enemy for m in slots},
        "critic_ally_alliance": critic_ally,
        **{f"critic_enemy_alliance_{m}": critic_enemy for m in slots},
    }


def _mask_key(group: str, kind: str) -> str:
    """The mask of a group's unit or building list: <group>_unit_mask, <group>_building_mask."""
    return f"{group}_{kind[:-1]}_mask"


def _entity_list_shapes(rows: int, n_chassis: int, n_state: int, max_weapons: int, n_weapon: int) -> dict:
    """Shapes of one entity list's arrays, by suffix (the mask apart)."""
    return {
        "chassis": (rows, n_chassis),
        "state": (rows, n_state),
        "weapons": (rows, max_weapons, n_weapon),
        "weapon_mask": (rows, max_weapons),
    }


def _shapes(observation: ObservationConfiguration, n_allyteams: int) -> dict[str, tuple[int, ...]]:
    """Every key of the observation (the terrain apart, added by the environment) and its shape, in order."""
    n_chassis = len(chassis_feature_names(observation))
    n_state = len(state_feature_names(observation))
    n_critic_state = len(critic_state_feature_names(observation))
    max_weapons = observation.maximum_weapons_per_unit
    n_weapon = len(weapon_feature_names(observation))
    self_prefix = _self_prefix(observation)
    shapes: dict[str, tuple[int, ...]] = {
        f"{self_prefix}_chassis": (n_chassis,),
        f"{self_prefix}_state": (n_state,),
        f"{self_prefix}_weapons": (max_weapons, n_weapon),
        f"{self_prefix}_weapon_mask": (max_weapons,),
    }
    groups = _groups(observation, n_allyteams)

    def add_lists(names: list[str]) -> None:
        for group in names:
            width = n_critic_state if _is_critic(group) else n_state
            for kind, rows in zip(("units", "buildings"), groups[group], strict=True):
                for suffix, shape in _entity_list_shapes(rows, n_chassis, width, max_weapons, n_weapon).items():
                    shapes[f"{group}_{kind}_{suffix}"] = shape
                    if suffix == "state":  # the mask after the state, as the keys always were
                        shapes[_mask_key(group, kind)] = (rows,)

    actor = [group for group in groups if not _is_critic(group)]
    add_lists(actor)
    shapes["context"] = (len(context_feature_names(observation)),)
    shapes["command_mask"] = (len(COMMANDS),)
    add_lists([group for group in groups if group not in actor])
    if observation.version >= 3:
        shapes.update({f"{group}_counts": (len(COUNT_FEATURES),) for group in groups})
    return shapes


class _DecisionTables:
    """What the observations of one decision share, for one ObservationConfiguration (``seeing``): each unit's
    chassis, weapons and state as rows of arrays, made once (the chassis and the weapons once per unit type); each
    observation then picks its rows (_DecisionTables.observation). The critic's lists of version 3 see from no unit:
    the same for every unit of an alliance, they are made once per alliance.

    The lists are ordered by the squared distance computed by numpy, whose square (x * x) may differ from Python's
    (x ** 2, until 2026-12-04) in the last bit: two units at the same distance to 1e-16 may come in the other order.
    """

    def __init__(
        self,
        raw: dict,
        configuration: ReinforcementLearningEnvironmentConfiguration,
        map_size: tuple[float, float],
        allyteams: list[int],
        seeing: ObservationConfiguration,
    ):
        self.raw = raw
        self.configuration = configuration
        self.map_size = map_size
        self.allyteams = allyteams
        self.seeing = seeing
        self.n_allyteams = len(set(allyteams))
        if seeing.version >= 3 and self.n_allyteams - 1 > seeing.maximum_enemy_alliances:
            raise ValueError(
                f"{self.n_allyteams - 1} enemy alliances, more than maximum_enemy_alliances "
                f"({seeing.maximum_enemy_alliances})"
            )
        self.shapes = _shapes(seeing, self.n_allyteams)
        self.groups = _groups(seeing, self.n_allyteams)
        units = raw["units"]
        self.units = units
        self.unit_types: dict = raw.get("unit_types") or {}
        self.index_of = {u["id"]: index for index, u in enumerate(units)}
        commander_death_ends_game = configuration.game.scenario.commander_death_ends_game
        self.is_vital = [bool(commander_death_ends_game and u["unit"] in COMMANDERS) for u in units]
        self.identifiers = np.array([u["id"] for u in units], dtype=np.int64)
        self.x = np.array([u["x"] for u in units], dtype=np.float64)
        self.z = np.array([u["z"] for u in units], dtype=np.float64)
        self.mobile = np.array(
            [bool(self.unit_types.get(u["unit"], {}).get("can_move", 1)) for u in units], dtype=bool
        )
        self.team_allyteam = np.array([allyteams[u["team"]] for u in units], dtype=np.int64)

        n = len(units)
        max_weapons = seeing.maximum_weapons_per_unit
        self.chassis = np.zeros((n, len(chassis_feature_names(seeing))), dtype=np.float32)
        self.weapons = np.zeros((n, max_weapons, len(weapon_feature_names(seeing))), dtype=np.float32)
        self.weapon_mask = np.zeros((n, max_weapons), dtype=np.float32)
        chassis_of: dict[tuple[str, bool], list[float]] = {}
        weapons_of: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Each unit's state seen by itself (the features relative to an observer are set by each observation), with
        # its orders seen (by its alliance) and hidden (by the others).
        state_names = state_feature_names(seeing)
        self.seen_state = np.zeros((n, len(state_names)), dtype=np.float64)
        self.hidden_state = np.zeros((n, len(state_names)), dtype=np.float64)
        for index, unit in enumerate(units):
            name = unit["unit"]
            unit_type = self.unit_types.get(name, {})
            if (name, self.is_vital[index]) not in chassis_of:
                chassis_of[name, self.is_vital[index]] = _chassis_features(unit, unit_type, seeing, self.is_vital[index])
            self.chassis[index] = chassis_of[name, self.is_vital[index]]
            if name not in weapons_of:
                weapons_of[name] = _unit_weapons(unit_type, seeing, configuration)
            self.weapons[index], self.weapon_mask[index] = weapons_of[name]
            self.seen_state[index] = _state_features(unit, unit, configuration, map_size, seeing)
            self.hidden_state[index] = _state_features(_hidden_orders(unit), unit, configuration, map_size, seeing)
        self.relative_columns = [state_names.index(name) for name in OBSERVER_RELATIVE_FEATURES]
        self.team_indicator_column = (
            state_names.index(TEAM_INDICATOR_FEATURES[0]) if TEAM_INDICATOR_FEATURES[0] in state_names else None
        )
        critic_names = critic_state_feature_names(seeing)
        self.critic_columns = [index for index, name in enumerate(state_names) if name in critic_names]
        # The critic's keys of version 3, by alliance of the observer.
        self._critic_keys: dict[int, dict[str, np.ndarray]] = {}

    def _relative_alliances(self, observer_allyteam: int) -> np.ndarray:
        """Each unit's alliance seen from ``observer_allyteam`` (relative_allyteams)."""
        relative = relative_allyteams(self.allyteams, observer_allyteam)
        return np.array([relative[allyteam] for allyteam in self.team_allyteam.tolist()], dtype=np.int64)

    def _units_and_buildings(self, selected: np.ndarray, key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The units, then the buildings, among the ``selected`` ones (a boolean per unit), each by ``key`` (stable:
        equal keys keep the order of raw["units"])."""
        lists = []
        for mobile in (True, False):
            indices = np.nonzero(selected & (self.mobile == mobile))[0]
            lists.append(indices[np.argsort(key[indices], kind="stable")])
        return lists[0], lists[1]

    def _fill(
        self,
        observation: dict[str, np.ndarray],
        group: str,
        members: tuple[np.ndarray, np.ndarray],
        relative: np.ndarray,
        observer: int | None,
    ) -> None:
        """Writes the lists of ``group`` (_groups) from ``members`` (the indices of its units and of its buildings,
        before truncation); ``observer``: the index of the observing unit, None for the critic of version 3."""
        seeing = self.seeing
        drawn = seeing.version >= 3 and _is_critic(group)
        rows_of = self.groups[group]
        size_x, size_z = self.map_size
        for kind, entities, rows in zip(("units", "buildings"), members, rows_of, strict=True):
            prefix = f"{group}_{kind}"
            if drawn:
                alliance = 0 if group == "critic_ally_alliance" else int(group.rsplit("_", 1)[1])
                absolute = self.allyteams_of_relative[alliance]
                seed = (self.raw["episode"], self.raw["episode_frame"], absolute, kind)
                kept = np.array(
                    _drawn(entities.tolist(), rows, lambda index: self.is_vital[index], seed), dtype=np.int64
                )
            else:
                kept = entities[:rows]
            count = len(kept)
            if count == 0:
                continue
            state = np.where((relative[kept] != 0)[:, None], self.hidden_state[kept], self.seen_state[kept])
            if observer is not None:
                relative_x = (self.x[kept] - self.x[observer]) * size_x
                relative_z = (self.z[kept] - self.z[observer]) * size_z
                state[:, self.relative_columns[0]] = relative_x / DISTANCE_SCALE
                state[:, self.relative_columns[1]] = relative_z / DISTANCE_SCALE
                state[:, self.relative_columns[2]] = np.hypot(relative_x, relative_z) / DISTANCE_SCALE
            if self.team_indicator_column is not None:
                state[:, self.team_indicator_column] = relative[kept] / max(self.n_allyteams - 1, 1)
            if drawn:
                state = state[:, self.critic_columns]
            observation[f"{prefix}_chassis"][:count] = self.chassis[kept]
            observation[f"{prefix}_state"][:count] = state
            observation[_mask_key(group, kind)][:count] = 1.0
            observation[f"{prefix}_weapons"][:count] = self.weapons[kept]
            observation[f"{prefix}_weapon_mask"][:count] = self.weapon_mask[kept]
        if seeing.version >= 3:
            vital = sum(self.is_vital[index] for index in (*members[0].tolist(), *members[1].tolist()))
            observation[f"{group}_counts"][:] = [
                float(np.log1p(number)) for number in (len(members[0]), len(members[1]), vital)
            ]

    def observation(self, unit_id: int, unit_name: str) -> dict[str, np.ndarray]:
        """The observation of the agent whose unit is ``unit_id`` (encode_observation)."""
        seeing = self.seeing
        configuration = self.configuration
        observation = {key: np.zeros(shape, dtype=np.float32) for key, shape in self.shapes.items()}
        observation["command_mask"][:] = [
            float(command in configuration.action.allowed_commands(unit_name)) for command in COMMANDS
        ]
        observer = self.index_of.get(unit_id)
        if observer is None:
            return observation
        observer_unit = self.units[observer]
        observer_allyteam = self.allyteams[observer_unit["team"]]
        relative = self._relative_alliances(observer_allyteam)
        self.allyteams_of_relative = {
            number: allyteam for allyteam, number in relative_allyteams(self.allyteams, observer_allyteam).items()
        }

        self_prefix = _self_prefix(seeing)
        observer_type = self.unit_types.get(unit_name, {})
        observation[f"{self_prefix}_chassis"][:] = _chassis_features(
            observer_unit, observer_type, seeing, self.is_vital[observer]
        )
        observation[f"{self_prefix}_state"][:] = _state_features(
            observer_unit, observer_unit, configuration, self.map_size, seeing, 0.0
        )
        observation[f"{self_prefix}_weapons"], observation[f"{self_prefix}_weapon_mask"] = _unit_weapons(
            observer_type, seeing, configuration
        )
        observation["context"][:] = _context_features(
            self.raw["episode_frame"],
            self.raw.get("frames_since_previous_decision", 0),
            configuration,
            self.map_size,
            seeing,
            self.raw.get("maximum_game_frames"),
        )

        size_x, size_z = self.map_size
        distance_squared = ((self.x - self.x[observer]) * size_x) ** 2 + ((self.z - self.z[observer]) * size_z) ** 2
        others = self.identifiers != unit_id
        allies = self._units_and_buildings((relative == 0) & others, distance_squared)
        enemy_alliances = {
            t: self._units_and_buildings(relative == t, distance_squared) for t in range(1, self.n_allyteams)
        }
        if seeing.version <= 2:
            members = {
                "ally": allies,
                "enemy": self._units_and_buildings(relative != 0, distance_squared),
                "allyteam0": (np.concatenate([[observer], allies[0]]).astype(np.int64), allies[1]),
                **{f"allyteam{t}": enemy_alliances[t] for t in range(1, self.n_allyteams)},
            }
            for group in self.groups:
                if group in members:
                    self._fill(observation, group, members[group], relative, observer)
            return observation

        members = {
            "actor_ally_alliance": allies,
            **{f"actor_enemy_alliance_{t}": enemy_alliances[t] for t in range(1, self.n_allyteams)},
        }
        for group in self.groups:
            if group in members:
                self._fill(observation, group, members[group], relative, observer)
        # The critic sees from no unit: each alliance whole, in the order of the unit numbers; the same for the whole
        # alliance of the observer.
        if observer_allyteam not in self._critic_keys:
            critic = {key: np.zeros(shape, dtype=np.float32) for key, shape in self.shapes.items()}
            critic_members = {
                "critic_ally_alliance": self._units_and_buildings(relative == 0, self.identifiers),
                **{
                    f"critic_enemy_alliance_{t}": self._units_and_buildings(relative == t, self.identifiers)
                    for t in range(1, self.n_allyteams)
                },
            }
            for group in self.groups:
                if group in critic_members:
                    self._fill(critic, group, critic_members[group], relative, None)
            self._critic_keys[observer_allyteam] = {
                key: values for key, values in critic.items() if key.startswith("critic_")
            }
        for key, values in self._critic_keys[observer_allyteam].items():
            observation[key][...] = values
        return observation


def encode_observations(
    raw: dict,
    observers: list[tuple[int, str, ObservationConfiguration | None]],
    configuration: ReinforcementLearningEnvironmentConfiguration,
    map_size: tuple[float, float],
    allyteams: list[int] | None = None,
) -> list[dict[str, np.ndarray]]:
    """The observations of several agents in the same game state, each given (its unit's number, its unit's name,
    what it sees: its ObservationConfiguration, None for the environment's); see encode_observation. What they share
    is made once (_DecisionTables)."""
    if allyteams is None:
        allyteams = configuration.game.scenario.allyteams
    tables: dict[int, _DecisionTables] = {}
    observations = []
    for unit_id, unit_name, observation_configuration in observers:
        seeing = observation_configuration or configuration.observation
        if id(seeing) not in tables:
            tables[id(seeing)] = _DecisionTables(raw, configuration, map_size, allyteams, seeing)
        observations.append(tables[id(seeing)].observation(unit_id, unit_name))
    return observations


def encode_observation(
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
    what the agent sees (default: the environment's, configuration.observation). The keys: _groups. For several
    agents at once: encode_observations.
    """
    return encode_observations(raw, [(unit_id, unit_name, observation_configuration)], configuration, map_size, allyteams)[0]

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


def observation_space(observation: ObservationConfiguration, n_allyteams: int) -> spaces.Dict:
    """The observation of an agent seeing ``observation`` in a game of ``n_allyteams`` alliances."""
    terrain_w, terrain_h = observation.terrain_resolution

    def box(key: str, shape: tuple[int, ...]) -> spaces.Box:
        if key.endswith("mask"):
            return spaces.Box(0, 1, shape, np.float32)
        if key.endswith("_counts"):
            return spaces.Box(0, np.inf, shape, np.float32)
        return spaces.Box(-np.inf, np.inf, shape, np.float32)

    return spaces.Dict(
        {
            **{key: box(key, shape) for key, shape in _shapes(observation, n_allyteams).items()},
            "terrain": spaces.Box(-np.inf, np.inf, (terrain_h, terrain_w, 4), np.float32),
        }
    )


def side_defeated(units: list[dict], teams: set[int], scenario: ScenarioConfiguration) -> bool:
    """True when the units of ``teams`` lost: none left, or, with scenario.commander_death_ends_game, no commander."""
    side = [u for u in units if u["team"] in teams]
    if scenario.commander_death_ends_game:
        return not any(u["unit"] in COMMANDERS for u in side)
    return not side


def team_reward(
    previous: dict,
    current: dict,
    initial_enemy_health: float,
    initial_ally_health: float,
    initial_enemies: int,
    configuration: ReinforcementLearningEnvironmentConfiguration,
    ally_teams: set[int],
) -> float:
    """Reward of one step for the alliance made of ``ally_teams``, from the unit states before and after it."""
    before = {u["id"]: u for u in previous["units"]}
    after = {u["id"]: u for u in current["units"]}

    def health_lost(allies: bool) -> float:
        return sum(
            max(0.0, unit["health"] - (after[identifier]["health"] if identifier in after else 0.0))
            for identifier, unit in before.items()
            if (unit["team"] in ally_teams) == allies
        )

    weights = configuration.rewards
    scenario = configuration.game.scenario
    enemy_teams = {u["team"] for u in [*before.values(), *after.values()]} - ally_teams
    # Not the difference of the numbers of enemies: factories build others.
    killed = sum(unit["team"] not in ally_teams and identifier not in after for identifier, unit in before.items())
    reward = weights.damage_dealt * health_lost(False) / max(initial_enemy_health, 1e-9)
    reward -= weights.damage_received * health_lost(True) / max(initial_ally_health, 1e-9)
    reward += weights.kill * killed / max(initial_enemies, 1)
    enemies_defeated_before = side_defeated(list(before.values()), enemy_teams, scenario)
    enemies_defeated = side_defeated(list(after.values()), enemy_teams, scenario)
    allies_defeated_before = side_defeated(list(before.values()), ally_teams, scenario)
    allies_defeated = side_defeated(list(after.values()), ally_teams, scenario)
    # Both sides defeated in the same step is a draw: neither victory nor defeat.
    if enemies_defeated and not enemies_defeated_before and not allies_defeated:
        reward += weights.victory
    # Once only: an alliance out of a game that goes on between others is still paid until the end.
    elif allies_defeated and not allies_defeated_before and not enemies_defeated:
        reward += weights.defeat
    return float(reward)


def merge_commands(raw: dict) -> None:
    """Add "command", "target_x" and "target_z" to each unit of ``raw`` from its "commands" text, sent by the gadget
    as "<unit>,<command>,<target x>,<target z>;..." (an empty target: none)."""
    orders = {}
    for entry in filter(None, raw.pop("commands", "").split(";")):
        identifier, command, *target = entry.split(",")
        x, z = (target + ["", ""])[:2]
        orders[int(identifier)] = (command, float(x) if x else None, float(z) if z else None)
    for unit in raw["units"]:
        command, x, z = orders.get(unit["id"], ("none", None, None))
        unit.update(command=command, target_x=x, target_z=z)
    # Not seen before they leave the factory: the observation has no feature to tell them from a damaged unit.
    raw["units"] = [unit for unit in raw["units"] if unit["command"] != "being_built"]


def visibility(
    raw: dict, ally_teams: set[int], map_size: tuple[float, float], resolution: tuple[int, int]
) -> np.ndarray:
    """(height, width) grid: 1 where a unit of ``ally_teams`` sees the cell centre (within its sight range; terrain
    does not block the view), 0 elsewhere."""
    width, height = resolution
    size_x, size_z = map_size
    cell_x = (np.arange(width) + 0.5) / width * size_x
    cell_z = (np.arange(height) + 0.5) / height * size_z
    grid = np.zeros((height, width), dtype=np.float32)
    unit_types = raw.get("unit_types") or {}
    for unit in raw["units"]:
        if unit["team"] in ally_teams:
            sight = unit_types.get(unit["unit"], {}).get("sight", 0.0)
            dx = (cell_x - unit["x"] * size_x) ** 2
            dz = (cell_z - unit["z"] * size_z) ** 2
            grid[dz[:, None] + dx[None, :] <= sight**2] = 1.0
    return grid


class ReinforcementLearningEnvironment:
    """One engine process running a game; episodes reset inside the match without reloading the game.

    The PettingZoo parallel API contract: reset(), step(), close(), observation_space(agent), action_space(agent),
    possible_agents and agents. The engine talks to Python over a TCP connection from the BridgeAI.
    """

    metadata = {"name": "beyond_all_reason"}

    def __init__(self, configuration: ReinforcementLearningEnvironmentConfiguration | None = None):
        self.configuration = configuration or ReinforcementLearningEnvironmentConfiguration()
        self.agents: list[str] = []
        self.run_directory: Path | None = None
        self._process: subprocess.Popen | None = None
        self._server: socket.socket | None = None
        self._connection: socket.socket | None = None
        self._reader = None
        game = self.configuration.game
        scenario = game.scenario
        # One agent per unit of every team the agents play, "team<t>_unit_<k>": the units placed; those built during an
        # episode take the next numbers (_born).
        self.possible_agents: list[str] = []
        self.agent_teams: list[int] = []
        # The unit of each agent (its name in the game); of an episode, for the agents of the units built.
        self._placed_unit_names: dict[str, str] = {}
        for team_index in game.agent_teams:
            names = [name for name, count in (scenario.teams[team_index].units or {}).items() for _ in range(count)]
            agents = [f"team{team_index}_unit_{rank}" for rank in range(len(names))]
            self.possible_agents += agents
            self._placed_unit_names.update(zip(agents, names, strict=True))
            self.agent_teams += [team_index] * len(agents)
        self._agent_unit_names = dict(self._placed_unit_names)
        self._team_of = dict(zip(self.possible_agents, self.agent_teams, strict=True))
        # The teams of agents with factories -> the names of their factories.
        self._factories = {
            team: {factory.unit for factory in scenario.teams[team].factories}
            for team in game.agent_teams
            if scenario.teams[team].factories
        }
        self._allyteams = scenario.allyteams

        # The observation of each team of agents (ReinforcementLearningEnvironmentConfiguration.team_observation).
        self._team_observations = {team: self.configuration.team_observation(team) for team in game.agent_teams}
        self._observation_spaces = {
            team: observation_space(observation, scenario.number_of_allyteams)
            for team, observation in self._team_observations.items()
        }
        self._action_space = spaces.Dict(
            {"command": spaces.Discrete(len(COMMANDS)), "target": spaces.Box(0, 1, (2,), np.float32)}
        )

        self._map_size = (1.0, 1.0)
        # Height, slope and water; the fourth channel, visibility, depends on the alliance.
        terrain_w, terrain_h = self.configuration.observation.terrain_resolution
        self._terrain = np.zeros((terrain_h, terrain_w, 3), dtype=np.float32)
        self._random = np.random.default_rng()
        self._episode = -1
        self._games_on_this_engine = 0
        self._agent_unit_ids: dict[str, int] = {}
        self._leftovers: set[int] = set()  # units of the previous episode still listed
        self._previous: dict | None = None
        # Of the episode: drawn at each reset when the scenario gives a range.
        self._maximum_game_frames = game.scenario.maximum_game_frames
        # Alliance -> (initial enemy health, initial ally health, initial number of enemies).
        self._initial: dict[int, tuple[float, float, int]] = {}

    def observation_space(self, agent: str) -> spaces.Dict:
        return self._observation_spaces[self._team_of[agent]]

    def action_space(self, agent: str) -> spaces.Dict:
        return self._action_space

    def _teams_of(self, allyteam: int) -> set[int]:
        return {team for team, other in enumerate(self._allyteams) if other == allyteam}

    def allyteam_of(self, agent: str) -> int:
        return self._allyteams[self._team_of[agent]]

    # --- Engine connection --------------------------------------------------------------------------------------

    def _send(self, message: dict) -> None:
        assert self._connection is not None
        self._connection.sendall((json.dumps(message, separators=(",", ":")) + "\n").encode())

    def _receive(self) -> dict:
        assert self._reader is not None
        line = self._reader.readline()
        if not line:
            log = self.run_directory / "engine_output.log" if self.run_directory else "the engine log"
            raise RuntimeError(f"The engine closed the connection, see {log}")
        return json.loads(line)

    def close(self) -> None:
        if self._connection is not None:
            with contextlib.suppress(OSError):
                self._send({"type": "quit"})
        if self._process is not None:
            # Under a "quit" the bridge AI stops, but the engine goes on running (a frozen window with graphics): it is
            # killed once the AI had time to log it. No replay is recorded here (run.py records them).
            try:
                self._process.wait(timeout=QUIT_DELAY_SECONDS)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        for resource in (self._reader, self._connection, self._server):
            if resource is not None:
                resource.close()
        self._process = self._connection = self._server = self._reader = None
        self.agents = []
        if self.run_directory is not None and not self.configuration.engine.keep_run_directory:
            shutil.rmtree(self.run_directory, ignore_errors=True)

    def _restart_engine_if_due(self) -> None:
        """Ends an engine that played its games (EngineConfiguration.games_before_engine_restart): the next reset starts
        a fresh one. Killed at once: under a "quit" the engine goes on running, and close() would wait for it in vain."""
        engine = self.configuration.engine
        due = (
            self._process is not None
            and not engine.graphics.show
            and engine.games_before_engine_restart is not None
            and self._games_on_this_engine >= engine.games_before_engine_restart
        )
        if due:
            self._process.kill()  # pyright: ignore[reportOptionalMemberAccess]  (due: an engine is running)
            self.close()

    def __enter__(self) -> "ReinforcementLearningEnvironment":
        return self

    def __exit__(self, *exception) -> None:
        self.close()

    def _players(self, port: int) -> list:
        """The BridgeAI on the first agent team (it talks to Python for every agent team); NullAI on the other agent
        teams, whose orders the gadget gives; each other team's own controller."""
        configuration = self.configuration
        game = configuration.game
        players = []
        for index, (team, player) in enumerate(zip(game.scenario.teams, game.players(), strict=True)):
            if index == game.agent_teams[0]:
                player = replace(
                    player,
                    options={
                        "port": str(port),
                        "decision_interval": str(configuration.action.decision_interval_frames),
                        "attack_snap_radius": f"{configuration.action.attack_snap_radius:g}",
                        "terrain_w": str(configuration.observation.terrain_resolution[0]),
                        "terrain_h": str(configuration.observation.terrain_resolution[1]),
                    },
                )
            elif index in game.agent_teams:
                player = replace(DoNothing().player(team.side), label=player.label)
            players.append(player)
        return players

    def _start(self) -> None:
        configuration = self.configuration
        build_bridge_ai()
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_directory = (
            RUNS_DIRECTORY / "reinforcement_learning_environments" / f"{timestamp}_{os.getpid()}_{id(self) % 100000}"
        )
        self._server = socket.create_server(("127.0.0.1", 0))
        self._server.settimeout(CONNECTION_TIMEOUT_SECONDS)
        port = self._server.getsockname()[1]
        match_configuration = MatchConfiguration(
            players=self._players(port),
            allyteams=self._allyteams,
            map_name=configuration.game.scenario.map_name,  # pyright: ignore[reportArgumentType]  (checked: one map)
            flat_map_squares=configuration.game.scenario.flat_map_squares,
            game_version=extension_game_name(),
            speed=configuration.engine.effective_speed,
            maximum_game_minutes=1_000_000,
            extra_mod_options={
                "deathmode": "neverend",
                "reinforcement_learning_full_vision": "1" if configuration.game.scenario.full_vision else "0",
                **controller_mod_options(configuration.game),
                **production_mod_options(
                    configuration.game,
                    (configuration.action.agent_fire_state, configuration.action.agent_move_state),
                ),
                **team_color_mod_options(configuration.game.scenario),
                **team_name_mod_options(configuration.game),
                **no_commander_mod_options(),
                **unit_limit_mod_options(),
            },
        )
        self._process = start_engine(match_configuration, self.run_directory, graphics=configuration.engine.graphics)
        try:
            self._connection, _ = self._server.accept()
        except TimeoutError as error:
            raise RuntimeError(f"The engine did not connect, see {self.run_directory / 'engine_output.log'}") from error
        self._reader = self._connection.makefile("r", encoding="utf-8")
        ready = self._receive()
        self._map_size = (float(ready["map"]["size_x"]), float(ready["map"]["size_z"]))
        unknown = [name for name in CATEGORIES if not ready["category_flags"][name]]
        if unknown:
            raise RuntimeError(f"The game has no category {unknown}: the observation version 2 needs them.")
        engine_armor_types = int(ready.get("num_armor_types", NUMBER_OF_ARMOR_TYPES))
        if engine_armor_types != NUMBER_OF_ARMOR_TYPES:
            raise RuntimeError(
                f"The engine reports {engine_armor_types} armor types, NUMBER_OF_ARMOR_TYPES is "
                f"{NUMBER_OF_ARMOR_TYPES}: update it in reinforcement_learning_environment.py for this game version."
            )
        terrain_w, terrain_h = self.configuration.observation.terrain_resolution
        terrain_msg = self._receive()
        self._terrain[:] = np.array(terrain_msg["data"], dtype=np.float32).reshape(terrain_h, terrain_w, 3)

    # --- Episodes -----------------------------------------------------------------------------------------------

    def _receive_observation(self) -> dict:
        raw = self._receive()
        raw["maximum_game_frames"] = self._maximum_game_frames
        merge_commands(raw)
        return raw

    def final_observations(self, agents: list[str]) -> dict[str, dict[str, np.ndarray]]:
        """The observations of ``agents`` in the last state received, those of dead units included (zeros, with their
        command_mask): for an RLlib adapter that ends an agent at its unit's death."""
        return self._observations(self._previous, agents)

    def _observations(self, raw: dict, agents: list[str]) -> dict[str, dict[str, np.ndarray]]:
        resolution = self.configuration.observation.terrain_resolution
        # Terrain with the visibility of each alliance that has agents, shared by its agents.
        terrains = {
            allyteam: np.concatenate(
                [self._terrain, visibility(raw, self._teams_of(allyteam), self._map_size, resolution)[..., None]],
                axis=2,
            )
            for allyteam in {self._allyteams[team] for team in self.agent_teams}
        }
        asked = set(agents)
        agents = [agent for agent in self._agent_unit_ids if agent in asked]
        encoded = encode_observations(
            raw,
            [
                (
                    self._agent_unit_ids[agent],
                    self._agent_unit_names[agent],
                    self._team_observations[self._team_of[agent]],
                )
                for agent in agents
            ],
            self.configuration,
            self._map_size,
            self._allyteams,
        )
        observations = {}
        for agent, observation in zip(agents, encoded, strict=True):
            observation["terrain"] = terrains[self.allyteam_of(agent)]
            observations[agent] = observation
        return observations

    def _information(self, raw: dict, allyteam: int) -> dict:
        """Information for the agents of ``allyteam``: allies and enemies are counted from its side."""
        allies = self._teams_of(allyteam)
        return {
            "episode": raw["episode"],
            "episode_frame": raw["episode_frame"],
            "frames_since_previous_decision": raw.get("frames_since_previous_decision", 0),
            "allies_alive": sum(u["team"] in allies for u in raw["units"]),
            "enemies_alive": sum(u["team"] not in allies for u in raw["units"]),
            # Who lost (scenario.commander_death_ends_game: a side can lose with units left); both: a draw.
            "allies_defeated": side_defeated(raw["units"], allies, self.configuration.game.scenario),
            "enemies_defeated": side_defeated(
                raw["units"], set(range(len(self._allyteams))) - allies, self.configuration.game.scenario
            ),
            "late_actions": raw["late_actions"],
            "maximum_lead_frames": raw.get("maximum_lead", 0),
        }

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._random = np.random.default_rng(seed)
        self._restart_engine_if_due()
        if self._process is None:
            self._start()
            self._games_on_this_engine = 0
        self._games_on_this_engine += 1
        self._episode += 1
        configuration = self.configuration
        states = unit_states(
            configuration.game, (configuration.action.agent_fire_state, configuration.action.agent_move_state)
        )
        spawns = spawn_positions(configuration.game.scenario, self._random)
        self._maximum_game_frames = configuration.game.scenario.draw_maximum_game_frames(self._random)
        self._send({"type": "reset", "episode": self._episode, "spawns": spawns, "states": states})
        raw = self._receive_observation()
        spawned = [int(identifier) for identifier in str(raw["spawned_units"]).split(",") if identifier]
        created = sum(identifier >= 0 for identifier in spawned)
        if created != len(spawns):
            raise RuntimeError(
                f"The reset created {created} of {len(spawns)} units, see {self.run_directory / 'engine_output.log'}"
            )
        # Units removed by the reset (the commanders, the previous episode) are still listed for one frame, and those that
        # were dying for a few seconds.
        self._leftovers = {u["id"] for u in raw["units"]} - set(spawned)
        raw["units"] = [u for u in raw["units"] if u["id"] not in self._leftovers]
        # Spawns come in team order, units in the order of their team, its factories last: the order of the agents.
        unit_ids_by_team: dict[int, list[int]] = {}
        for spawn, unit_id in zip(spawns, spawned, strict=True):
            unit_ids_by_team.setdefault(spawn["team"], []).append(unit_id)
        self._agent_unit_ids = {}
        self._agent_unit_names = dict(self._placed_unit_names)
        for agent in self._placed_unit_names:
            self._agent_unit_ids[agent] = unit_ids_by_team[self._team_of[agent]][int(agent.rsplit("_", 1)[1])]
        self._initial = {}
        for allyteam in {self._allyteams[team] for team in self.agent_teams}:
            allies = self._teams_of(allyteam)
            enemies = [u for u in raw["units"] if u["team"] not in allies]
            friends = [u for u in raw["units"] if u["team"] in allies]
            self._initial[allyteam] = (
                sum(u["maximum_health"] for u in enemies),
                sum(u["maximum_health"] for u in friends),
                len(enemies),
            )
        self._previous = raw
        self.agents = list(self._agent_unit_ids)
        infos = {agent: self._information(raw, self.allyteam_of(agent)) for agent in self.agents}
        return self._observations(raw, self.agents), infos

    def _born(self, raw: dict) -> list[str]:
        """The agents of the units that left the factories, or were captured, since the last decision: the next numbers
        of their team, in the order of the unit numbers."""
        if not self._factories:
            return []
        known = set(self._agent_unit_ids.values())
        born = []
        for unit in sorted(raw["units"], key=lambda unit: unit["id"]):
            team = unit["team"]
            if unit["id"] in known or team not in self._factories or unit["unit"] in self._factories[team]:
                continue
            rank = sum(self._team_of[agent] == team for agent in self._agent_unit_ids)
            agent = f"team{team}_unit_{rank}"
            self._team_of[agent] = team
            self._agent_unit_ids[agent] = unit["id"]
            self._agent_unit_names[agent] = unit["unit"]
            born.append(agent)
        return born

    def step(self, actions: dict[str, dict]):
        """One decision. An alliance wins or loses together: every agent born before this step has its alliance's
        reward at every step, also once its unit is dead. A dead unit leaves ``agents`` and has no observation, so no action,
        but it is neither terminated nor truncated before the end of the episode, whose last step gives every agent
        its observation, reward and end. A multi-agent library thus adds what a dead agent earned to its last action.
        """
        if not self.agents:
            raise RuntimeError("The episode is over: call reset().")
        orders = []
        for agent in self.agents:
            action = actions.get(agent)
            if action is None:
                continue
            command = COMMANDS[int(action["command"])]
            if command == "continue" or command not in self.configuration.action.allowed_commands(
                self._agent_unit_names[agent]
            ):
                continue
            x, z = np.clip(np.asarray(action["target"], dtype=float), 0.0, 1.0)
            orders.append(f"{self._agent_unit_ids[agent]},{command},{x:.6f},{z:.6f}")
        self._send({"type": "actions", "orders": ";".join(orders)})
        raw = self._receive_observation()
        # Until each is gone: its number may then come back, on a unit of this episode.
        self._leftovers &= {u["id"] for u in raw["units"]}
        raw["units"] = [u for u in raw["units"] if u["id"] not in self._leftovers]

        assert self._previous is not None
        rewards_by_allyteam = {
            allyteam: team_reward(
                self._previous, raw, *initial, self.configuration, ally_teams=self._teams_of(allyteam)
            )
            for allyteam, initial in self._initial.items()
        }
        self._previous = raw
        unit_teams = {u["id"]: u["team"] for u in raw["units"]}
        # The episode ends when one alliance at most is not defeated (no unit left, or no commander).
        scenario = self.configuration.game.scenario
        alliances = set(self._allyteams)
        episode_over = sum(not side_defeated(raw["units"], self._teams_of(a), scenario) for a in alliances) <= 1
        time_over = raw["episode_frame"] >= self._maximum_game_frames

        still_playing = []
        for agent in self.agents:
            if unit_teams.get(self._agent_unit_ids[agent]) == self._team_of[agent]:
                still_playing.append(agent)
            else:  # dead or captured; its number may come back, on another unit or in its team
                self._agent_unit_ids[agent] = NO_UNIT
        # No agent left to decide also ends it, even if scripted alliances could fight on.
        terminated = episode_over or not still_playing or (time_over and self.configuration.time_limit_ends_game)
        over = terminated or time_over
        # The agents already there, dead or not: one born now has no reward, and is not born when the episode ends.
        present = list(self._agent_unit_ids)
        playing = [] if over else still_playing + self._born(raw)
        reporting = present if over else playing

        observations = self._observations(raw, reporting)
        rewards = {agent: rewards_by_allyteam[self.allyteam_of(agent)] for agent in present}
        terminations = dict.fromkeys(present, terminated)
        truncations = dict.fromkeys(present, time_over and not terminated)
        infos = {agent: self._information(raw, self.allyteam_of(agent)) for agent in reporting}
        self.agents = playing
        return observations, rewards, terminations, truncations, infos
