"""A scenario: the situation of a game (map, teams and alliances, how they start), whoever plays it.

A scenario says nothing of who plays each team: GameConfiguration (game.py) adds one controller per team. Each team
has a faction and an alliance (allyteam: allied teams share victory and vision). A team either starts normally (a
commander and its economy) or, when ``units`` is given, with exactly these units placed on the map; the game
extension's gadget places them at the start of the game, or at each reset of the reinforcement learning environment.
"""

from dataclasses import dataclass, field

import numpy as np

from .installation import DEFAULT_MAP
from .production import Factory, Income
from .start_script import FRAMES_PER_SECOND, Side
from .units import COMMANDERS

# Distance kept from the map border by the default spawn zones (fraction of the map), so no unit starts on the edge.
SPAWN_MARGIN = 0.02

# Team colours (red, green, blue in [0, 255]), Beyond All Reason's first two for two alliances.
BLUE = (0, 77, 255)
RED = (255, 16, 5)


@dataclass
class SpawnZone:
    """A rectangle of the map where a team's units start, each drawn uniformly at random inside it.

    Fractions of the map: x from the west edge (0) to the east edge (1), z from the north edge (0) to the south edge
    (1). A minimum equal to its maximum makes a line, or a point: deterministic positions.
    """

    x_minimum: float = 0.0
    x_maximum: float = 1.0
    z_minimum: float = 0.0
    z_maximum: float = 1.0

    def __post_init__(self) -> None:
        if not (0 <= self.x_minimum <= self.x_maximum <= 1 and 0 <= self.z_minimum <= self.z_maximum <= 1):
            raise ValueError(f"a spawn zone needs 0 <= minimum <= maximum <= 1 on x and z: {self}")


# Between the centre of a factory and any placed unit, or the edge of the map, in game units (elmos): a tier 1 factory
# is ~100 elmos wide, and a unit created on it would be stuck.
FACTORY_CLEARANCE = 110.0


@dataclass
class RandomBases:
    """Where the teams start, drawn for each game: one base per team, anywhere on the map, at least ``minimum_distance``
    apart; its factories at its centre, its units at random around them, within ``radius``. Every placement of the teams
    comes out (side by side, one above the other, in diagonal, one in the middle...), for any number of teams; each team
    has the same chances to get each place. Lengths in game units (elmos): the map must be a flat map of a known size
    (flat_map_squares)."""

    radius: float = 300.0
    minimum_distance: float = 1000.0

    def __post_init__(self) -> None:
        if self.radius <= 2 * FACTORY_CLEARANCE:
            raise ValueError(f"radius must leave room around the factories (over {2 * FACTORY_CLEARANCE:g}): {self.radius}")
        if self.minimum_distance <= 0:
            raise ValueError(f"minimum_distance must be positive: {self.minimum_distance}")


@dataclass
class TeamConfiguration:
    """One team: its faction, how it starts (and where), the alliance it belongs to, and its colour."""

    # One faction, or a list: each game of a run then draws one (reproducibly, from the game's seed).
    side: Side | list[Side] = "Armada"
    # Unit name -> number: the team starts with exactly these units, or (minimum, maximum): a number drawn uniformly
    # for each game (each episode of the environment), with the spawn positions. None: a normal start (commander).
    units: dict[str, int | tuple[int, int]] | None = None
    # Teams with the same allyteam number are allies: they share victory and vision, and never fight each other.
    # None: an alliance of its own. Numbers only group teams; their values do not matter.
    allyteam: int | None = None
    # Where the placed units start, in [0, 1]: the share of the team's alliance band taken from the map edge. The
    # alliances split the map width into equal bands, in order (two alliances: the west half and the east half);
    # 1 fills the band, 0.2 only the fifth of it nearest the edge (a middle band is taken around its centre). The zone
    # covers the whole map height, SPAWN_MARGIN apart from the border.
    spawn_depth: float = 1.0
    # An explicit zone instead, for full control (spawn_depth is then unused).
    spawn_zone: SpawnZone | None = None
    # (red, green, blue) in [0, 255], set by the game extension's gadget. None: the game's own colour (its
    # AutoColorPicker, which can change from a game to the next).
    color: tuple[int, int, int] | None = None
    # Factories placed with the units (production.py), the resources they spend, and how many units the team can have
    # alive at once, its factories apart, as the game's own limit (None: no limit): its factories wait until one dies.
    factories: list[Factory] = field(default_factory=list)
    income: Income | None = None
    maximum_units: int | None = None

    def __post_init__(self) -> None:
        if self.factories and self.units is None:
            raise ValueError("factories come with placed units (units), not with a normal start")
        if self.factories and self.income is None:
            raise ValueError("factories need an income: without resources they build nothing")
        if self.maximum_units is not None and self.maximum_units < sum(
            count[1] if isinstance(count, tuple) else count for count in (self.units or {}).values()
        ):
            raise ValueError(f"maximum_units ({self.maximum_units}) is less than the units the team starts with")
        if not 0 <= self.spawn_depth <= 1:
            raise ValueError(f"spawn_depth must be in [0, 1], not {self.spawn_depth}")
        if self.color is not None and (len(self.color) != 3 or not all(0 <= value <= 255 for value in self.color)):
            raise ValueError(f"color must be (red, green, blue) in [0, 255], not {self.color}")
        for name, count in (self.units or {}).items():
            minimum, maximum = count if isinstance(count, tuple) else (count, count)
            if not 1 <= minimum <= maximum:
                raise ValueError(f"{name}: a number of units, or (minimum, maximum) with 1 <= minimum <= maximum")

    @property
    def has_drawn_units(self) -> bool:
        """True when the number of some of its units is drawn for each game ((minimum, maximum))."""
        return any(isinstance(count, tuple) for count in (self.units or {}).values())


@dataclass
class ScenarioConfiguration:
    """What happens in the game: teams grouped in alliances fight until one alliance is left, or until the time
    limit."""

    teams: list[TeamConfiguration]
    # One map, or a list: the games of a run then take the maps in turn (match i plays map i % len), so each
    # map gets the same number of matches. Maps must be downloaded first
    # (python scripts/download_game_data.py --map "<name>"); the reinforcement learning environment needs a single map.
    map_name: str | list[str] = DEFAULT_MAP
    # (width, height) in map squares (multiples of 128): map_name is then a flat map generated with this size
    # the first time it is needed, if game_data/maps/ does not have it yet.
    flat_map_squares: tuple[int, int] | None = None
    # Game time limit: of a game, or of an episode of the reinforcement learning environment. There, (shortest, longest)
    # draws it for each episode; the games of run.py take the longest.
    maximum_game_minutes: float | tuple[float, float] = 60.0
    # Every alliance sees the whole map. The reinforcement learning environment needs it: the engine drops attack
    # orders on units the team does not see.
    full_vision: bool = False
    # The game ends when an alliance has lost its commanders (units.COMMANDERS, placed with its units): that alliance
    # loses, whatever it has left. False: an alliance loses when it has no unit left.
    commander_death_ends_game: bool = False
    # Where the teams start, instead of their spawn_depth or spawn_zone: a base each, drawn for each game.
    random_bases: RandomBases | None = None

    def __post_init__(self) -> None:
        if any(team.factories for team in self.teams) and self.random_bases is None:
            raise ValueError("factories need random_bases: they stand at the centre of their team's base")
        if self.random_bases is not None and self.flat_map_squares is None:
            raise ValueError("random_bases needs a flat map of a known size (flat_map_squares)")
        if self.random_bases is not None and any(team.units is None for team in self.teams):
            raise ValueError("random_bases needs placed units (units) in every team")
        if isinstance(self.maximum_game_minutes, tuple) and not (
            0 < self.maximum_game_minutes[0] <= self.maximum_game_minutes[1]
        ):
            raise ValueError(f"maximum_game_minutes must be (shortest, longest), not {self.maximum_game_minutes}")
        if len(set(self.allyteams)) < 2:
            raise ValueError("a scenario requires at least 2 alliances")
        if not self.map_name:
            raise ValueError("map_name must be a map or a non-empty list of maps")
        if len({team.units is None for team in self.teams}) > 1:
            raise ValueError("either every team has placed units, or none (a normal start)")
        if self.commander_death_ends_game:
            with_commander = {
                allyteam
                for team, allyteam in zip(self.teams, self.allyteams, strict=True)
                if set(team.units or {}) & COMMANDERS
            }
            if with_commander != set(self.allyteams):
                raise ValueError("commander_death_ends_game needs placed units with a commander in every alliance")

    @property
    def allyteams(self) -> list[int]:
        """Alliance of each team, numbered 0, 1, ... in order of first appearance."""
        numbers: dict[object, int] = {}
        for index, team in enumerate(self.teams):
            key = ("own", index) if team.allyteam is None else ("shared", team.allyteam)
            numbers.setdefault(key, len(numbers))
        return [numbers[("own", i) if t.allyteam is None else ("shared", t.allyteam)] for i, t in enumerate(self.teams)]

    @property
    def number_of_allyteams(self) -> int:
        return len(set(self.allyteams))

    @property
    def places_units(self) -> bool:
        """True when the teams start with placed units instead of a commander."""
        return self.teams[0].units is not None

    def placed_units(self, team_index: int) -> int:
        """Number of units a team starts with, its factories apart; the maximum when it is drawn for each game."""
        return sum(maximum_count(count) for count in (self.teams[team_index].units or {}).values())

    def units_per_allyteam(self) -> list[int]:
        """Number of units each alliance can have alive at once, buildings apart: those placed (the maximum when it is
        drawn for each game), or maximum_units for a team whose factories build others."""
        counts = [0] * self.number_of_allyteams
        for index, allyteam in enumerate(self.allyteams):
            counts[allyteam] += self.maximum_team_units(index)
        return counts

    def maximum_team_units(self, team_index: int) -> int:
        """Number of units a team can have alive at once, its factories apart."""
        team = self.teams[team_index]
        if team.factories and team.maximum_units is not None:
            return team.maximum_units
        return self.placed_units(team_index)

    def buildings_per_allyteam(self) -> list[int]:
        """Number of buildings of each alliance: its factories."""
        counts = [0] * self.number_of_allyteams
        for team, allyteam in zip(self.teams, self.allyteams, strict=True):
            counts[allyteam] += len(team.factories)
        return counts

    def spawn_zone(self, team_index: int) -> SpawnZone:
        """Where the placed units of team ``team_index`` start: its spawn_zone, or the zone of its spawn_depth."""
        team = self.teams[team_index]
        if team.spawn_zone is not None:
            return team.spawn_zone
        allyteam, number = self.allyteams[team_index], self.number_of_allyteams
        band_minimum, band_maximum = allyteam / number, (allyteam + 1) / number
        width = (band_maximum - band_minimum - SPAWN_MARGIN) * team.spawn_depth
        if allyteam == 0:  # anchored on the west edge
            x_minimum = band_minimum + SPAWN_MARGIN
            x_maximum = x_minimum + width
        elif allyteam == number - 1:  # anchored on the east edge
            x_maximum = band_maximum - SPAWN_MARGIN
            x_minimum = x_maximum - width
        else:  # a middle band: around its centre
            centre = (band_minimum + band_maximum) / 2
            x_minimum, x_maximum = centre - width / 2, centre + width / 2
        return SpawnZone(x_minimum, x_maximum, SPAWN_MARGIN, 1 - SPAWN_MARGIN)

    @property
    def longest_game_minutes(self) -> float:
        minutes = self.maximum_game_minutes
        return minutes[1] if isinstance(minutes, tuple) else minutes

    @property
    def maximum_game_frames(self) -> int:
        """The time limit, the longest one when it is drawn for each game."""
        return int(self.longest_game_minutes * 60 * FRAMES_PER_SECOND)

    def draw_maximum_game_frames(self, random: np.random.Generator) -> int:
        """The time limit of one game."""
        if not isinstance(self.maximum_game_minutes, tuple):
            return self.maximum_game_frames
        return int(random.uniform(*self.maximum_game_minutes) * 60 * FRAMES_PER_SECOND)


def maximum_count(count: int | tuple[int, int]) -> int:
    """The largest number of units a count of TeamConfiguration.units can give."""
    return count[1] if isinstance(count, tuple) else count


# Draws of the bases before giving up: far more than a possible placement needs.
MAXIMUM_BASE_DRAWS = 10_000
SQUARE_SIZE = 8  # elmos


def base_centres(scenario: ScenarioConfiguration, random: np.random.Generator) -> np.ndarray:
    """The centre of each team's base (RandomBases), in elmos: (number of teams, 2). All are drawn again until they are
    far enough from each other, so that no team is favoured."""
    bases, size = scenario.random_bases, _flat_map_size(scenario)
    for _ in range(MAXIMUM_BASE_DRAWS):
        centres = random.uniform(bases.radius, size - bases.radius, (len(scenario.teams), 2))
        distances = np.linalg.norm(centres[:, None] - centres[None, :], axis=-1)
        if (distances[np.triu_indices(len(centres), 1)] >= bases.minimum_distance).all():
            return centres
    raise ValueError(f"{len(scenario.teams)} bases {bases.minimum_distance:g} elmos apart do not fit on a map of {size}")


def _flat_map_size(scenario: ScenarioConfiguration) -> np.ndarray:
    return np.array(scenario.flat_map_squares, dtype=float) * SQUARE_SIZE


def _base_spawns(scenario: ScenarioConfiguration, random: np.random.Generator) -> list[dict]:
    """spawn_positions with random_bases: each team's units, then its factories. The factories stand in a row across
    their exits (the gadget turns them towards the centre of the map along its main axis)."""
    bases, size = scenario.random_bases, _flat_map_size(scenario)
    spawns = []
    for team_index, (team, centre) in enumerate(zip(scenario.teams, base_centres(scenario, random), strict=True)):
        to_middle = np.abs(size / 2 - centre)
        across = np.array([0.0, 1.0]) if to_middle[0] >= to_middle[1] else np.array([1.0, 0.0])
        places = [
            centre + across * 2 * FACTORY_CLEARANCE * (rank - (len(team.factories) - 1) / 2)
            for rank in range(len(team.factories))
        ]

        def entry(unit: str, position: np.ndarray, team_index: int = team_index) -> dict:
            x, z = (position / size).tolist()
            return {"team": team_index, "unit": unit, "x": x, "z": z}

        for name, count in (team.units or {}).items():
            if isinstance(count, tuple):
                count = int(random.integers(count[0], count[1] + 1))
            for _ in range(count):
                while True:  # uniform in the disc, off the factories
                    offset = random.uniform(-bases.radius, bases.radius, 2)
                    position = centre + offset
                    if np.hypot(*offset) <= bases.radius and all(
                        np.hypot(*(position - place)) >= FACTORY_CLEARANCE for place in places
                    ):
                        break
                spawns.append(entry(name, position))
        spawns += [entry(factory.unit, place) for factory, place in zip(team.factories, places, strict=True)]
    return spawns


def spawn_positions(scenario: ScenarioConfiguration, random: np.random.Generator) -> list[dict]:
    """One spawn entry per placed unit, in team order: {"team", "unit", "x", "z"}; the factories of a team after its
    units.

    Each unit is drawn uniformly at random in its team's spawn zone (ScenarioConfiguration.spawn_zone), and a number
    of units given as (minimum, maximum) uniformly in it, from ``random``: the same seed gives the same game.
    """
    if scenario.random_bases is not None:
        return _base_spawns(scenario, random)
    spawns = []
    for team_index, team in enumerate(scenario.teams):
        zone = scenario.spawn_zone(team_index)
        for name, count in (team.units or {}).items():
            if isinstance(count, tuple):
                count = int(random.integers(count[0], count[1] + 1))
            for _ in range(count):
                x = float(random.uniform(zone.x_minimum, zone.x_maximum))
                z = float(random.uniform(zone.z_minimum, zone.z_maximum))
                spawns.append({"team": team_index, "unit": name, "x": x, "z": z})
    return spawns
