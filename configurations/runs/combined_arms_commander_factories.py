"""combined_arms_commander_factories, AttackNearest on both sides, the commanders staying at their bases: the pace of
the factories, whether the bases are fair.

Watch it with: python scripts/run.py configurations/runs/combined_arms_commander_factories.py --show --matches 1 --speed 2
Measure it with: python scripts/run.py configurations/runs/combined_arms_commander_factories.py --matches 100
Results go to runs/combined_arms_commander_factories/.
"""

from beyond_all_reason_environment import AttackNearest, GameConfiguration, RunConfiguration
from beyond_all_reason_environment.scenarios import combined_arms_commander_factories

configuration = RunConfiguration(
    name="combined_arms_commander_factories",
    game=GameConfiguration(
        combined_arms_commander_factories,
        controllers=[AttackNearest(keep_commander_back=True), AttackNearest(keep_commander_back=True)],
    ),
    matches=4,
    parallel=4,
)
