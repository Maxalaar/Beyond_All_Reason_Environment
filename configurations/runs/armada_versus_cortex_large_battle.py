"""A very large battle: UNITS_PER_ARMY Armada units against as many Cortex units, both played by AttackNearest.

The mix of armada_versus_cortex_battle (bots, vehicles, artillery, aircraft) scaled, on the same small map. Scripted:
thousands of agents would take minutes per decision to encode.

Watch it with: python scripts/run.py configurations/runs/armada_versus_cortex_large_battle.py
Without a window: python scripts/run.py configurations/runs/armada_versus_cortex_large_battle.py --no-show
"""

from dataclasses import replace

from beyond_all_reason_environment import (
    AttackNearest,
    EngineConfiguration,
    GameConfiguration,
    GraphicsConfiguration,
    RunConfiguration,
)
from beyond_all_reason_environment.scenarios import armada_versus_cortex_battle

# 2000: 4000 units in the game. 4000 (8000 in the game) lags with the window.
UNITS_PER_ARMY = 2000


def scaled(counts: dict) -> dict:
    """The same mix, for UNITS_PER_ARMY units in all."""
    total = sum(counts.values())
    return {unit: round(count * UNITS_PER_ARMY / total) for unit, count in counts.items()}


configuration = RunConfiguration(
    name="armada_versus_cortex_large_battle",
    game=GameConfiguration(
        scenario=replace(
            armada_versus_cortex_battle,
            teams=[replace(team, units=scaled(team.units)) for team in armada_versus_cortex_battle.teams],
        ),
        controllers=[AttackNearest(interval_seconds=1.0), AttackNearest(interval_seconds=1.0)],
    ),
    matches=1,
    parallel=1,
    first_seed=1,
    # speed None: real time with the window (+ and - change it in game), as fast as possible without.
    engine=EngineConfiguration(
        speed=None,
        graphics=GraphicsConfiguration(show=True, sound=False, fullscreen=True, camera_keys="zqsd"),
    ),
)
