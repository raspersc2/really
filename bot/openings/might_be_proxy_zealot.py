import numpy as np
from cython_extensions.units_utils import cy_closest_to
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit

from ares import AresBot
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import KeepUnitSafe, AMove
from bot.combat.base_combat import BaseCombat

from bot.combat.ground_range_combat import GroundRangeCombat
from bot.openings.opening_base import OpeningBase
from bot.openings.proxy_zealot import ProxyZealot


class MightBeProxyZealot(OpeningBase):
    proxy_zealot: OpeningBase
    ground_range_combat: BaseCombat

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self.proxy_zealot = ProxyZealot()
        self.ground_range_combat = GroundRangeCombat(ai, ai.config, ai.mediator)
        await self.proxy_zealot.on_start(ai)

    async def on_step(self) -> None:
        await self.proxy_zealot.on_step()
        _target: Point2 = self.attack_target
        stalkers: list[Unit] = self.ai.mediator.get_own_army_dict[UnitTypeId.STALKER]
        prisms: list[Unit] = self.ai.mediator.get_own_army_dict[UnitTypeId.WARPPRISM]
        self.ground_range_combat.execute(stalkers, target=_target)
        if prisms:
            # `cy_closest_to` segfaults on an empty list, so no traceback in the logs
            prism_target: Point2 = (
                cy_closest_to(_target, stalkers).position
                if stalkers
                else self._macro_location
            )
            grid: np.ndarray = self.ai.mediator.get_air_grid
            for p in prisms:
                man: CombatManeuver = CombatManeuver()
                man.add(KeepUnitSafe(p, grid))
                man.add(AMove(p, prism_target))
                self.ai.register_behavior(man)

    def on_unit_destroyed(self, unit_tag):
        self.proxy_zealot.on_unit_destroyed(unit_tag)
