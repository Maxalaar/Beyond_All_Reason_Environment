"""Versions of the observation: a version never changes (the policies trained on it play with it), and each team of
agents sees with its own observation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from beyond_all_reason_environment.controllers import Agent, AttackNearest, DoNothing
from beyond_all_reason_environment.game import GameConfiguration
from beyond_all_reason_environment.reinforcement_learning_environment import (
    ReinforcementLearningEnvironment,
    chassis_feature_names,
    context_feature_names,
    critic_state_feature_names,
    encode_observation,
    state_feature_names,
    weapon_feature_names,
)
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
    ObservationConfiguration,
    ReinforcementLearningEnvironmentConfiguration,
)

from .observation_fixture import MAP_SIZE, OBSERVER, RAW, SCENARIO, configuration

# The observation of version 1 on observation_fixture.RAW, made by the code from before the versions (2026-11-08).
# Never to be made again: a difference is a change of version 1, which the policies trained on it would not survive.
VERSION_1 = Path(__file__).parent / "data" / "observation_version_1.npz"


def test_version_1_gives_what_it_always_gave():
    frozen = np.load(VERSION_1)
    observation = encode_observation(RAW, OBSERVER, "armpw", configuration(), MAP_SIZE)
    space = ReinforcementLearningEnvironment(configuration()).observation_space("team0_unit_0")

    assert set(observation) == set(frozen.files) - {"terrain_shape"}
    for key, values in observation.items():
        assert np.array_equal(values, frozen[key]), key
        assert space[key].shape == values.shape, key
    assert space["terrain"].shape == tuple(frozen["terrain_shape"])


def test_an_unknown_version_is_refused():
    with pytest.raises(ValueError, match="unknown observation version"):
        ObservationConfiguration(version=99)


def two_teams_of_agents(observation_of_team_2: ObservationConfiguration | None):
    """Agents on teams 0 and 2 (enemies); team 2 with its own observation if given."""
    return ReinforcementLearningEnvironmentConfiguration(
        game=GameConfiguration(
            SCENARIO, [Agent(), AttackNearest(), Agent(observation=observation_of_team_2), DoNothing()]
        ),
        observation=ObservationConfiguration(maximum_ally_units=3, maximum_enemy_units=4),
    )


def test_each_team_of_agents_sees_with_its_own_observation():
    environment = ReinforcementLearningEnvironment(
        two_teams_of_agents(ObservationConfiguration(maximum_weapons_per_unit=1))
    )
    team_0, team_2 = environment.observation_space("team0_unit_0"), environment.observation_space("team2_unit_0")

    assert (team_0["self_weapons"].shape[0], team_2["self_weapons"].shape[0]) == (4, 1)
    # Counts left unset follow the game, from the side of the agents' alliances.
    assert team_2["enemy_units_chassis"].shape[0] == team_0["enemy_units_chassis"].shape[0] + 1
    observation = encode_observation(
        RAW,
        5,
        "armpw",
        environment.configuration,
        MAP_SIZE,
        observation_configuration=environment._team_observations[2],
    )
    assert observation["self_weapons"].shape == team_2["self_weapons"].shape
    assert observation["self_weapon_mask"].tolist() == [1.0]


def test_without_its_own_observation_a_team_sees_with_the_environments():
    environment = ReinforcementLearningEnvironment(two_teams_of_agents(None))
    assert environment.observation_space("team0_unit_0") is not environment.observation_space("team2_unit_0")
    assert environment.observation_space("team0_unit_0") == environment.observation_space("team2_unit_0")


def test_every_team_of_agents_needs_the_terrain_resolution_of_the_environment():
    with pytest.raises(ValueError, match="same resolution"):
        two_teams_of_agents(ObservationConfiguration(terrain_resolution=(32, 32)))


def test_an_agent_with_its_own_observation_is_still_an_agent_like_the_others():
    own = Agent(observation=ObservationConfiguration(maximum_weapons_per_unit=1))
    assert own == Agent() and hash(own) == hash(Agent())
    assert replace(own, observation=None).observation is None


def test_version_2_is_version_1_and_what_units_are_and_what_weapons_hit():
    raw = {
        **RAW,
        "unit_types": {
            **RAW["unit_types"],
            # The observer is an anti-aircraft bot: its weapon targets the air only.
            "armpw": {
                **RAW["unit_types"]["armpw"],
                "is_amphibious": 1,
                "weapons": [{**RAW["unit_types"]["armpw"]["weapons"][0], "targets_air": 1}],
            },
            "armstump": {
                **RAW["unit_types"]["armstump"],
                "weapons": [{**weapon, "targets_surface": 1} for weapon in RAW["unit_types"]["armstump"]["weapons"]],
            },
            "armllt": {**RAW["unit_types"]["armllt"], "is_aircraft": 1},
        },
    }
    version_1 = configuration()
    version_2 = replace(version_1, observation=replace(version_1.observation, version=2))
    first = encode_observation(raw, OBSERVER, "armpw", version_1, MAP_SIZE)
    second = encode_observation(raw, OBSERVER, "armpw", version_2, MAP_SIZE)
    chassis = chassis_feature_names(version_2.observation)
    weapon = weapon_feature_names(version_2.observation)

    assert chassis[: len(chassis_feature_names(version_1.observation))] == chassis_feature_names(version_1.observation)
    assert chassis[-5:] == ["is_aircraft", "is_ship", "is_hovercraft", "is_underwater", "is_amphibious"]
    assert weapon[-3:] == ["targets_air", "targets_surface", "targets_underwater"]
    for key, values in first.items():
        assert np.array_equal(second[key][..., : values.shape[-1]], values), key
    assert second["self_chassis"][-5:].tolist() == [0, 0, 0, 0, 1]
    assert second["self_weapons"][0, -3:].tolist() == [1, 0, 0]
    # The enemy building (armllt) is the only enemy building; its row says aircraft here.
    assert second["enemy_buildings_chassis"][0, chassis.index("is_aircraft")] == 1
    space = ReinforcementLearningEnvironment(version_2).observation_space("team0_unit_0")
    assert all(space[key].shape == values.shape for key, values in second.items())


def commander_arena(commander_death_ends_game: bool) -> ReinforcementLearningEnvironmentConfiguration:
    """observation_fixture's game with a commander placed in each alliance, the commander rule on or off."""
    teams = [
        replace(team, units={**team.units, "armcom": 1}) if index in (0, 2, 3) else team
        for index, team in enumerate(SCENARIO.teams)
    ]
    scenario = replace(SCENARIO, teams=teams, commander_death_ends_game=commander_death_ends_game)
    base = configuration()
    return replace(
        base,
        game=replace(base.game, scenario=scenario),
        observation=replace(base.observation, version=3, maximum_ally_units=4, maximum_enemy_units=5),
    )


# The commanders of the version 3 tests: one allied (team 0) and one enemy (team 2), where units 2 and 5 are.
RAW_WITH_COMMANDERS = {
    **RAW,
    "units": [
        *RAW["units"],
        {**RAW["units"][1], "id": 9, "unit": "armcom"},
        {**RAW["units"][4], "id": 10, "unit": "armcom"},
    ],
    "unit_types": {**RAW["unit_types"], "armcom": RAW["unit_types"]["armstump"]},
}


def version_2_name(key: str) -> str | None:
    """The key of version 2 holding the same entities as ``key`` of version 3; None for the actor's enemies and the
    critic (who sees from no unit in version 3)."""
    for new, old in (
        ("actor_self_", "self_"),
        ("actor_ally_alliance_", "ally_"),
    ):
        if key.startswith(new):
            return old + key[len(new) :]
    return key if key in ("context", "command_mask") else None


def test_version_3_is_version_2_with_is_vital_and_without_the_team_indicator():
    with_rule = commander_arena(commander_death_ends_game=True)
    version_2 = replace(with_rule, observation=replace(with_rule.observation, version=2))
    chassis = chassis_feature_names(with_rule.observation)

    assert chassis == [*chassis_feature_names(version_2.observation), "is_vital"]
    assert state_feature_names(version_2.observation)[-1] == "allyteam_id_normalized"
    assert state_feature_names(with_rule.observation) == state_feature_names(version_2.observation)[:-1]
    second = encode_observation(RAW_WITH_COMMANDERS, OBSERVER, "armpw", version_2, MAP_SIZE)
    third = encode_observation(RAW_WITH_COMMANDERS, OBSERVER, "armpw", with_rule, MAP_SIZE)
    compared = 0
    for key, values in third.items():
        old = version_2_name(key)
        if old is None or key.endswith("_counts"):
            continue
        # The state loses its last column, the chassis gains one: both keep the columns of version 2 in front.
        width = values.shape[-1] - 1 if key.endswith("_chassis") else values.shape[-1]
        assert np.array_equal(values[..., :width], second[old][..., :width]), key
        compared += 1
    assert compared == 4 + 2 * 5 + 2  # self, the ally alliance's 2 lists, context, command_mask

    def vital_units(observation, group):
        mask = observation[f"{group}_unit_mask"] == 1
        return sorted(observation[f"{group}_units_chassis"][mask, -1].tolist())

    assert third["actor_self_chassis"][-1] == 0  # a Pawn
    assert vital_units(third, "actor_ally_alliance") == [0, 0, 0, 1]
    assert vital_units(third, "actor_enemy_alliance_1") == [0, 0, 1]  # team 2
    assert vital_units(third, "actor_enemy_alliance_2") == [0]  # team 3
    assert vital_units(third, "critic_enemy_alliance_1") == [0, 0, 1]
    space = ReinforcementLearningEnvironment(with_rule).observation_space("team0_unit_0")
    assert set(space) == {*third, "terrain"}  # the environment adds the terrain
    assert all(space[key].shape == values.shape for key, values in third.items())

    # Without the commander rule, a commander is a unit like the others.
    without_rule = encode_observation(RAW_WITH_COMMANDERS, OBSERVER, "armpw", commander_arena(False), MAP_SIZE)
    assert vital_units(without_rule, "actor_ally_alliance") == [0, 0, 0, 0]
    assert vital_units(without_rule, "actor_enemy_alliance_1") == [0, 0, 0]


def test_version_3_gives_each_enemy_alliance_its_own_lists_and_empty_slots_beyond_them():
    with_rule = commander_arena(commander_death_ends_game=True)
    # Room for 4 enemy alliances in a game of 2: slots 3 and 4 stay empty.
    four_slots = replace(with_rule, observation=replace(with_rule.observation, maximum_enemy_alliances=4))
    observation = encode_observation(RAW_WITH_COMMANDERS, OBSERVER, "armpw", four_slots, MAP_SIZE)
    state = state_feature_names(four_slots.observation)
    x = state.index("x")

    # Enemy alliance 1 is team 2 (units 5, 6, the commander 10 and the building 7), 2 is team 3 (unit 8).
    first, second = "actor_enemy_alliance_1", "actor_enemy_alliance_2"
    assert observation[f"{first}_unit_mask"].sum() == 3 and observation[f"{first}_building_mask"].sum() == 1
    assert observation[f"{first}_buildings_state"][0, x] == pytest.approx(0.75)  # the building 7
    assert observation[f"{second}_unit_mask"].sum() == 1
    assert observation[f"{second}_units_state"][0, x] == pytest.approx(0.50)  # the unit 8
    for slot in (3, 4):
        for group in (f"actor_enemy_alliance_{slot}", f"critic_enemy_alliance_{slot}"):
            assert not observation[f"{group}_unit_mask"].any() and not observation[f"{group}_counts"].any()
    space = ReinforcementLearningEnvironment(four_slots).observation_space("team0_unit_0")
    assert set(space) == {*observation, "terrain"}
    assert all(space[key].shape == values.shape for key, values in observation.items())

    # Fewer slots than the game's enemy alliances: refused.
    with pytest.raises(ValueError, match="maximum_enemy_alliances"):
        replace(with_rule, observation=replace(with_rule.observation, maximum_enemy_alliances=1))


def test_version_3_counts_every_list_before_its_truncation():
    with_rule = commander_arena(commander_death_ends_game=True)
    cut = replace(
        with_rule,
        observation=replace(
            with_rule.observation,
            maximum_ally_units=1,
            maximum_enemy_units=1,
            maximum_units_per_enemy_allyteam=1,
        ),
    )
    observation = encode_observation(RAW_WITH_COMMANDERS, OBSERVER, "armpw", cut, MAP_SIZE)

    def counts(group):
        return np.expm1(observation[f"{group}_counts"]).round().astype(int).tolist()

    # (units, buildings, vital units). The observer (unit 1, a Pawn of team 0) is not among its allies.
    assert counts("actor_ally_alliance") == [4, 0, 1]  # units 2, 3, 4 and the commander 9
    assert counts("actor_enemy_alliance_1") == [3, 1, 1]  # team 2: units 5, 6, the commander 10, the building 7
    assert counts("actor_enemy_alliance_2") == [1, 0, 0]  # team 3: unit 8
    assert counts("critic_ally_alliance") == [5, 0, 1]  # the whole alliance, the observer among them
    assert counts("critic_enemy_alliance_1") == [3, 1, 1]
    assert counts("critic_enemy_alliance_2") == [1, 0, 0]
    assert observation["actor_ally_alliance_unit_mask"].sum() == 1  # the lists themselves are cut
    assert observation["actor_enemy_alliance_1_unit_mask"].sum() == 1

    # Versions 1 and 2 have no counts.
    version_2 = replace(cut, observation=replace(cut.observation, version=2))
    assert not any(
        key.endswith("_counts") for key in encode_observation(RAW_WITH_COMMANDERS, OBSERVER, "armpw", version_2, MAP_SIZE)
    )


def test_version_3_critic_sees_from_no_unit():
    with_rule = commander_arena(commander_death_ends_game=True)
    critic_keys = [key for key in observation_space_keys(with_rule) if key.startswith("critic_")]
    # Units 1, 2 and 3 are of the same alliance (team 0), unit 4 of the allied team 1.
    seen_by = {
        unit: encode_observation(RAW_WITH_COMMANDERS, unit, name, with_rule, MAP_SIZE)
        for unit, name in ((1, "armpw"), (3, "armstump"), (4, "armpw"))
    }
    for key in critic_keys:
        assert np.array_equal(seen_by[1][key], seen_by[3][key]), key
        assert np.array_equal(seen_by[1][key], seen_by[4][key]), key

    names = critic_state_feature_names(with_rule.observation)
    assert names == [n for n in state_feature_names(with_rule.observation) if n not in ("relative_x", "relative_z", "distance")]
    observation = seen_by[1]
    assert observation["critic_ally_alliance_units_state"].shape[-1] == len(names)
    # The whole alliance, in the order of the unit numbers: 1, 2, 3, 4 (team 1), then the commander 9.
    xs = observation["critic_ally_alliance_units_state"][:, names.index("x")]
    assert xs[:5].tolist() == pytest.approx([0.30, 0.32, 0.25, 0.28, 0.32])


def observation_space_keys(configuration):
    return set(ReinforcementLearningEnvironment(configuration).observation_space("team0_unit_0"))


def test_version_3_critic_keeps_the_vital_units_and_draws_the_others_the_same_for_its_alliance():
    with_rule = commander_arena(commander_death_ends_game=True)
    # Two rows for the 5 units of the alliance (1, 2, 3, 4 and the commander 9), and for the 3 of enemy alliance 1.
    cut = replace(
        with_rule,
        observation=replace(with_rule.observation, maximum_ally_units=1, maximum_units_per_enemy_allyteam=2),
    )
    names = chassis_feature_names(cut.observation)
    kept = {}
    for unit, name in ((1, "armpw"), (2, "armpw"), (3, "armstump")):
        observation = encode_observation(RAW_WITH_COMMANDERS, unit, name, cut, MAP_SIZE)
        for group in ("critic_ally_alliance", "critic_enemy_alliance_1"):
            chassis = observation[f"{group}_units_chassis"]
            assert observation[f"{group}_unit_mask"].tolist() == [1, 1]
            assert chassis[:, names.index("is_vital")].sum() == 1  # the commander is always kept
        kept[unit] = observation["critic_ally_alliance_units_state"].copy()
        assert np.expm1(observation["critic_ally_alliance_counts"]).round().tolist() == [5, 0, 1]  # before the draw
    assert np.array_equal(kept[1], kept[2]) and np.array_equal(kept[1], kept[3])  # one draw for the alliance

    # Another moment of the game, another draw: over 20 frames, the unit kept beside the commander changes.
    states = {
        encode_observation({**RAW_WITH_COMMANDERS, "episode_frame": frame}, 1, "armpw", cut, MAP_SIZE)[
            "critic_ally_alliance_units_state"
        ].tobytes()
        for frame in range(0, 20 * 32, 32)
    }
    assert len(states) > 1


# The observation of version 3 on RAW_WITH_COMMANDERS in commander_arena(True), made on 2026-11-28. Never to be made
# again: a difference is a change of version 3, which the policies trained on it would not survive.
VERSION_3 = Path(__file__).parent / "data" / "observation_version_3.npz"


def test_version_3_gives_what_it_always_gave():
    frozen = np.load(VERSION_3)
    configuration = commander_arena(commander_death_ends_game=True)
    observation = encode_observation(RAW_WITH_COMMANDERS, OBSERVER, "armpw", configuration, MAP_SIZE)
    space = ReinforcementLearningEnvironment(configuration).observation_space("team0_unit_0")

    assert set(observation) == set(frozen.files) - {"terrain_shape"}
    for key, values in observation.items():
        assert np.array_equal(values, frozen[key]), key
        assert space[key].shape == values.shape, key
    assert space["terrain"].shape == tuple(frozen["terrain_shape"])


def test_version_4_is_version_3_and_the_length_of_the_game():
    version_3 = commander_arena(commander_death_ends_game=True)
    version_4 = replace(version_3, observation=replace(version_3.observation, version=4))
    # This game lasts 6 minutes, whatever the longest of the scenario.
    raw = {**RAW_WITH_COMMANDERS, "maximum_game_frames": 6 * 60 * 30}
    third = encode_observation(raw, OBSERVER, "armpw", version_3, MAP_SIZE)
    fourth = encode_observation(raw, OBSERVER, "armpw", version_4, MAP_SIZE)
    assert set(third) == set(fourth)
    for key, values in third.items():
        assert np.array_equal(fourth[key][:5] if key == "context" else fourth[key], values), key
    names = context_feature_names(version_4.observation)
    context = dict(zip(names, fourth["context"].tolist(), strict=True))
    assert names[:-1] == context_feature_names(version_3.observation)
    assert context["game_duration_ten_minutes"] == pytest.approx(0.6)
    assert context["episode_time_fraction"] == pytest.approx(RAW["episode_frame"] / (6 * 60 * 30))
    space = ReinforcementLearningEnvironment(version_4).observation_space("team0_unit_0")
    assert all(space[key].shape == values.shape for key, values in fourth.items())


# The observation of version 4 on RAW_WITH_COMMANDERS in commander_arena(True), made on 2026-12-24. Never to be made
# again: a difference is a change of version 4, which the policies trained on it would not survive.
VERSION_4 = Path(__file__).parent / "data" / "observation_version_4.npz"


def test_version_4_gives_what_it_always_gave():
    frozen = np.load(VERSION_4)
    base = commander_arena(commander_death_ends_game=True)
    configuration = replace(base, observation=replace(base.observation, version=4))
    observation = encode_observation(RAW_WITH_COMMANDERS, OBSERVER, "armpw", configuration, MAP_SIZE)
    assert set(observation) == set(frozen.files)
    for key, values in observation.items():
        assert np.array_equal(values, frozen[key]), key
