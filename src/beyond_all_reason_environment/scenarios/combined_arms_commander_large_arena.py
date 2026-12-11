"""combined_arms_commander_arena_rear_spawn at a larger scale: the same units, more of them (above all the Pawns, which
die fast), on a flat map twice as wide and twice as high, for twice as long.

Both sides: a commander, 6 Shellshockers, 10 Stouts and 40 Pawns (57 units; 19 in the arena), on a flat
2048×2048-elmo map (4 times the arena's area), 4 game-minutes; each side spawned in the rear of its half (spawn_depth
0.5: x from 0.02 to 0.26 of the map for the west side); the game ends when a commander dies, its side loses.

Ranges (combined_arms_commander_arena): Pawn 180, commander 300, Stout 350, Shellshocker 710 elmos. At the start, the
two fronts are 0.48 × 2048 ≈ 980 elmos apart (≈ 490 in the arena, already beyond the Stouts' range): no unit is in
range, and the whole map is no longer within the artillery's reach (710 elmos: 69 % of the arena's width, 35 % here).
A commander crosses the map in ~55 s (37.5 elmos/s), a Pawn in ~24 s.

Made to see how a policy trained in the arena behaves at a larger scale (scripts/play_games.py --scenario in
Beyond_All_Reason_Reinforcement_Learning). A Checkpoint keeps the observation it was trained on: its lists keep the
nearest units only (18 allies, 19 enemies for the arena's policies), the enemy commander among them or not, and their
counts (the number of units before truncation) go beyond what it saw in training.

Typical game:
    GameConfiguration(combined_arms_commander_large_arena, controllers=[Agent(), AttackNearest()])
"""

from dataclasses import replace

from ..scenario import BLUE, RED, TeamConfiguration
from ..units import units
from .combined_arms_commander_arena import combined_arms_commander_arena

ARMY = {
    units.armada.commander: 1,
    units.armada.vehicle.t1.shellshocker: 6,
    units.armada.vehicle.t1.stout: 10,
    units.armada.bot.t1.pawn: 40,
}

combined_arms_commander_large_arena = replace(
    combined_arms_commander_arena,
    map_name="flat_arena_2048x2048",
    flat_map_squares=(256, 256),  # 256 squares × 8 elmos = 2048 elmos
    teams=[
        TeamConfiguration(units=dict(ARMY), spawn_depth=0.5, color=BLUE),
        TeamConfiguration(units=dict(ARMY), spawn_depth=0.5, color=RED),
    ],
    maximum_game_minutes=4.0,
)
