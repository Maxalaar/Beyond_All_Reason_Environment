"""Combined arms around a commander, with factories: each side starts with a commander and two factories, whose units
arrive during the whole game, from a base placed at random; the game ends when a commander dies, its side loses.

Both sides: a commander and no army (as in the real game, every unit comes from a factory), a Bot Lab that builds
Pawns and a Vehicle Plant that builds two Stouts, then a Shellshocker, over and over, paid by the same income
(production.py). The factories build 5 times faster than the game's, so that the income sets the pace. 100 units at
most per side at once, as the game's own limit: never reached by the policies so far (74), so the factories go on during
the whole game. Flat map of 2048×2048 elmos, 8 game-minutes. The bases are at least 1300 elmos apart, in any
direction: side by side, one above the other, in diagonal.

Why: in combined_arms_commander_large_arena everything is decided in one clash (57 units per side, ~18 left after 40
decisions), then the last units hunt the commander. Units arriving all along the game leave choices: attack at once or
wait for reinforcements, keep the commander safe, destroy the enemy's factories.

Typical game:
    GameConfiguration(combined_arms_commander_factories, controllers=[AttackNearest(), AttackNearest()])
"""

from ..production import Factory, Income, RepeatQueue
from ..scenario import BLUE, RED, RandomBases, ScenarioConfiguration, TeamConfiguration
from ..units import units

PAWN = units.armada.bot.t1.pawn
STOUT = units.armada.vehicle.t1.stout
SHELLSHOCKER = units.armada.vehicle.t1.shellshocker


def _team(color: tuple[int, int, int]) -> TeamConfiguration:
    return TeamConfiguration(
        units={units.armada.commander: 1},
        factories=[
            Factory(units.armada.factory.t1.bot_lab, RepeatQueue((PAWN,)), build_speed=5.0),
            Factory(units.armada.factory.t1.vehicle_plant, RepeatQueue((STOUT, STOUT, SHELLSHOCKER)), build_speed=5.0),
        ],
        income=Income(),
        maximum_units=100,
        color=color,
    )


combined_arms_commander_factories = ScenarioConfiguration(
    map_name="flat_arena_2048x2048",
    flat_map_squares=(256, 256),  # 256 squares × 8 elmos = 2048 elmos
    teams=[_team(BLUE), _team(RED)],
    random_bases=RandomBases(radius=250.0, minimum_distance=1300.0),
    maximum_game_minutes=8.0,
    full_vision=True,
    commander_death_ends_game=True,
)
