"""Configuration of the reinforcement learning environment (ReinforcementLearningEnvironment: unit fights; the
factories and the income are the scenario's, the agents play the units they build).

A ReinforcementLearningEnvironmentConfiguration is made of separate parts, each answering one question:

    game         GameConfiguration        the game: a scenario (map, teams, alliances, placed units, start
                                          positions, episode length) and who plays each team, Agent() for the
                                          agents (game.py, shared with the runs of games)
    observation  ObservationConfiguration what each agent sees
    action       ActionConfiguration      what each agent can do, and how often it decides
    rewards      RewardWeights            how the agents are rewarded
    engine       EngineConfiguration      how the engine runs (window, speed), without effect on the results

Scenarios (beyond_all_reason_environment.scenarios) only define the situation; an experiment (a training
configuration) chooses the scenario, the controllers and the other parts.
"""

from dataclasses import dataclass, field, replace

from .controllers import FIRE_AT_WILL, MANOEUVRE, Agent, HoldAndFire
from .engine_configuration import EngineConfiguration
from .game import GameConfiguration
from .scenarios.five_versus_five import five_versus_five

# Every command an agent may give, in the order of the action index. A unit type only gets the ones listed for it
# in ActionConfiguration.commands; the others are masked.
COMMANDS = ("continue", "move", "fight", "attack", "stop")


# The versions of the observation, the features each one gives (reinforcement_learning_environment.py). A version
# never changes once a policy was trained on it: a new feature makes a new version, and the policies of the old ones
# still play.
OBSERVATION_VERSIONS = (1, 2, 3, 4)


@dataclass
class ObservationConfiguration:
    """What each agent sees. Entity lists take the nearest entities, up to these counts (padded and masked).

    A count left to None takes every unit, or building, the game can have in that list (resolved by
    ReinforcementLearningEnvironmentConfiguration).
    """

    # Which features (OBSERVATION_VERSIONS). 1: the observation of every policy trained before 2026-11-08. 2: version 1,
    # and what a unit is (aircraft, ship, hovercraft, submarine, amphibious) and what each weapon can hit (air,
    # surface, under water), from the game's own categories. 3 (2026-11-28, frozen by tests/data/observation_version_3.npz):
    # version 2 and whether a unit is vital (is_vital), without allyteam_id_normalized, the counts of every list, each
    # enemy alliance in its own lists, the keys named actor_* and critic_*, the critic seen from no unit. 4 (2026-12-24,
    # frozen by tests/data/observation_version_4.npz): version 3 and the length of the game (its time limit) at the end
    # of the context, the scale of episode_time_fraction, as the map's size is that of the positions.
    version: int = 1
    # Actor observation: units of the agent's alliance (other than its own), and of the enemy alliances: all of them
    # combined in versions 1 and 2, each enemy alliance in its own lists in version 3.
    maximum_ally_units: int | None = None
    maximum_enemy_units: int | None = None
    maximum_ally_buildings: int | None = None
    maximum_enemy_buildings: int | None = None
    # Weapon slots per entity (up to this many weapon tokens, padded).
    maximum_weapons_per_unit: int = 4
    # Critic observation: budgets per enemy alliance (distinct from the combined actor budgets above).
    maximum_units_per_enemy_allyteam: int | None = None
    maximum_buildings_per_enemy_allyteam: int | None = None
    # Version 3: slots for enemy alliances, in the actor's and the critic's observations (those of no alliance stay
    # empty, so that one network plays games of different numbers of alliances). None: the game's.
    maximum_enemy_alliances: int | None = None
    # Terrain observation: the map resampled to this fixed (width, height) grid.
    # Channels: normalised height, slope in [0,1), water mask, and the visibility of the agent's alliance (1 where
    # one of its units sees: within sight range, without terrain occlusion). The first three are constant within an
    # episode; visibility is updated every decision step.
    terrain_resolution: tuple[int, int] = (64, 64)

    def __post_init__(self) -> None:
        if self.version not in OBSERVATION_VERSIONS:
            raise ValueError(f"unknown observation version {self.version}, known: {OBSERVATION_VERSIONS}")
        if self.terrain_resolution[0] < 1 or self.terrain_resolution[1] < 1:
            raise ValueError("terrain_resolution dimensions must be at least 1")

    def resolved(self, game: GameConfiguration) -> "ObservationConfiguration":
        """A copy where every None count is replaced by the number of units, or buildings, the game can have there."""
        counts = game.scenario.units_per_allyteam()
        buildings = game.scenario.buildings_per_allyteam()
        # The largest list any agent can see: over the alliances that have agents.
        agent_allyteams = {game.scenario.allyteams[team] for team in game.agent_teams}

        def chosen(value: int | None, default: int) -> int:
            return default if value is None else value

        enemy_alliances = game.scenario.number_of_allyteams - 1
        if self.maximum_enemy_alliances is not None and self.maximum_enemy_alliances < enemy_alliances:
            raise ValueError(
                f"maximum_enemy_alliances ({self.maximum_enemy_alliances}) is less than the game's {enemy_alliances}"
            )

        def enemies(numbers: list[int]) -> int:
            if self.version >= 3:  # one list per enemy alliance: the largest enemy alliance
                return max(numbers[b] for a in agent_allyteams for b in range(len(numbers)) if b != a)
            return max(sum(numbers) - numbers[a] for a in agent_allyteams)  # every enemy alliance in one list

        return replace(
            self,
            maximum_ally_units=chosen(self.maximum_ally_units, max(counts[a] for a in agent_allyteams) - 1),
            maximum_enemy_units=chosen(self.maximum_enemy_units, enemies(counts)),
            maximum_ally_buildings=chosen(self.maximum_ally_buildings, max(buildings[a] for a in agent_allyteams)),
            maximum_enemy_buildings=chosen(self.maximum_enemy_buildings, enemies(buildings)),
            maximum_buildings_per_enemy_allyteam=chosen(self.maximum_buildings_per_enemy_allyteam, max(buildings)),
            maximum_units_per_enemy_allyteam=chosen(self.maximum_units_per_enemy_allyteam, max(counts)),
            maximum_enemy_alliances=chosen(self.maximum_enemy_alliances, enemy_alliances),
        )


@dataclass
class ActionConfiguration:
    """What each agent can do, and how often it decides."""

    # Commands allowed per unit name; "default" for the other units.
    commands: dict[str, list[str]] = field(default_factory=lambda: {"default": list(COMMANDS)})
    # "attack" targets the enemy nearest to the clicked point within this radius (game units), otherwise ignored.
    attack_snap_radius: float = 60.0
    # Frames between two decisions (30 frames = 1 game second); the last order goes on in between.
    decision_interval_frames: int = 32
    # Fire and move states of the agents' units, as a player would set them. Manoeuvre (the game's default) lets a
    # unit move to reach the target of an "attack" order; on hold position the engine drops an attack out of range.
    agent_fire_state: int = FIRE_AT_WILL
    agent_move_state: int = MANOEUVRE

    def __post_init__(self) -> None:
        if self.decision_interval_frames < 1:
            raise ValueError("decision_interval_frames must be at least 1")
        for unit, allowed in self.commands.items():
            unknown = set(allowed) - set(COMMANDS)
            if unknown:
                raise ValueError(f"unknown commands for {unit}: {sorted(unknown)}, known: {COMMANDS}")

    def allowed_commands(self, unit_name: str) -> list[str]:
        return self.commands.get(unit_name, self.commands.get("default", list(COMMANDS)))


@dataclass
class RewardWeights:
    """Reward of each step, shared by the agents of an alliance. Damages are fractions of the total health of the
    side (the alliance, or all its enemies)."""

    damage_dealt: float = 1.0
    damage_received: float = 1.0
    # Per enemy destroyed, divided by the number of enemies.
    kill: float = 0.5
    victory: float = 1.0
    defeat: float = -1.0


@dataclass
class ReinforcementLearningEnvironmentConfiguration:
    """Everything a ReinforcementLearningEnvironment needs: a game, and how the agents see, act and are rewarded in
    it."""

    game: GameConfiguration = field(
        default_factory=lambda: GameConfiguration(five_versus_five, controllers=[Agent(), HoldAndFire()])
    )
    observation: ObservationConfiguration = field(default_factory=ObservationConfiguration)
    action: ActionConfiguration = field(default_factory=ActionConfiguration)
    rewards: RewardWeights = field(default_factory=RewardWeights)
    engine: EngineConfiguration = field(default_factory=EngineConfiguration)
    # A game that reaches its time limit: False cuts it (truncated: a learning algorithm goes on with the value it
    # expects from there), True ends it (terminated: a draw is worth the rewards received, 0 with victory and defeat only).
    time_limit_ends_game: bool = False

    def __post_init__(self) -> None:
        scenario = self.game.scenario
        if not self.game.agent_teams:
            raise ValueError("the environment needs at least one team played by the agents (controllers.Agent)")
        if not scenario.places_units:
            raise ValueError("the environment needs placed units (team units), not a normal start")
        if not isinstance(scenario.map_name, str):
            raise ValueError("the environment plays a single map, not a list")
        if not scenario.full_vision:
            raise ValueError(
                "the environment needs scenario.full_vision: the engine drops attack orders on units the team does "
                "not see"
            )
        for team in scenario.teams:
            if team.factories and team.maximum_units is None:
                raise ValueError("the environment needs maximum_units with factories: it sizes the lists of the observation")
            if team.factories and not scenario.commander_death_ends_game:
                raise ValueError(
                    "the environment needs commander_death_ends_game with factories: a side whose units are all dead "
                    "is not defeated while its factories build others"
                )
            if not isinstance(team.side, str):
                raise ValueError(f"the environment needs one faction per team, not {team.side!r}")
        for team_index in self.game.agent_teams:
            if scenario.teams[team_index].has_drawn_units:
                raise ValueError(
                    f"team {team_index} is played by the agents: its numbers of units must be fixed (the agents are "
                    "its units); draw the numbers of the other teams"
                )
        # replace() makes a copy: an ObservationConfiguration shared by several configurations stays untouched.
        self.observation = self.observation.resolved(self.game)
        for team_index in self.game.agent_teams:
            observation = self.team_observation(team_index)
            # The bridge sends the terrain at one resolution.
            if observation.terrain_resolution != self.observation.terrain_resolution:
                raise ValueError(
                    f"team {team_index} sees the terrain at {observation.terrain_resolution}, the environment at "
                    f"{self.observation.terrain_resolution}: every team of agents needs the same resolution"
                )

    def team_observation(self, team_index: int) -> ObservationConfiguration:
        """What the agents of the team ``team_index`` see: its controller's observation, else the environment's."""
        own = getattr(self.game.controllers[team_index], "observation", None)
        return self.observation if own is None else own.resolved(self.game)
