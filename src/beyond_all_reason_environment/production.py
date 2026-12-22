"""The production of units during the game: the factories a team starts with, who gives them their orders, and the
resources they spend.

    TeamConfiguration(
        units={units.armada.commander: 1, units.armada.bot.t1.pawn: 10},
        factories=[Factory(units.armada.factory.t1.bot_lab, RepeatQueue((units.armada.bot.t1.pawn,)))],
        income=Income(metal_per_second=40.0, energy_per_second=800.0),
        maximum_units=60,
    )

The factories are the game's own: the engine builds the units, at the factories' speed and at the units' cost, and a
destroyed factory produces nothing more. The game is meant to be learnt in three parts (extraction of the resources,
production, combat): here the resources are given (Income, the same whatever the team holds) and the production follows
a script (RepeatQueue), so that only the combat is played. Another Production (an artificial intelligence of the game, a
learnt policy) can replace the script without changing the combat.

Everything runs in the gadget lua/game_extension/luarules/gadgets/reinforcement_learning_production.lua.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Production:
    """Base class: who gives a factory its orders."""

    def queue(self) -> tuple[str, ...]:
        """The units the gadget makes the factory build, over and over."""
        raise NotImplementedError


@dataclass(frozen=True)
class RepeatQueue(Production):
    """The same units, in this order, over and over (a unit named twice is built twice as often)."""

    units: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "units", tuple(self.units))
        if not self.units:
            raise ValueError("a RepeatQueue needs at least one unit")

    def queue(self) -> tuple[str, ...]:
        return self.units


@dataclass(frozen=True)
class Factory:
    """A factory the team starts with (units.<faction>.factory), and who gives it its orders."""

    unit: str
    production: Production
    # Times the game's own build speed. A tier 1 factory spends ~7 metal per second on its units at 1: with an income
    # beyond it, the factory sets the pace, not the income.
    build_speed: float = 1.0

    def __post_init__(self) -> None:
        if self.build_speed <= 0:
            raise ValueError(f"build_speed must be positive, not {self.build_speed}")


@dataclass(frozen=True)
class Income:
    """Resources given to a team every second of game time, whatever it holds on the map; the commander's own small
    production adds to it. It sets the pace of the factories: a unit advances only as fast as it is paid for. The team
    starts with nothing in store, and keeps at most STORAGE_SECONDS of income (reinforcement_learning_production.lua)."""

    metal_per_second: float = 40.0
    energy_per_second: float = 800.0

    def __post_init__(self) -> None:
        if self.metal_per_second < 0 or self.energy_per_second < 0:
            raise ValueError(f"an income cannot be negative: {self}")
