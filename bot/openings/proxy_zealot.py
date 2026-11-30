from typing import Any

from sc2.unit import Unit

from ares import AresBot, UnitRole, WORKER_TYPES
from ares.behaviors.macro import AutoSupply, BuildWorkers, MacroPlan, SpawnController
from cython_extensions import cy_closest_to, cy_distance_to_squared, cy_towards
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.units import Units

from ares.consts import EngagementResult, LOSS_DECISIVE_OR_WORSE
from bot.combat.base_combat import BaseCombat
from bot.combat.probe_proxy_builder import ProbeProxyBuilder
from bot.consts import (
    PROXY_ZEALOT_PLAN,
    PROXY_ZEALOT_PLAN_3G,
    PROXY_ZEALOT_PLAN_LITE_A,
    PROXY_ZEALOT_PLAN_LITE_B,
    PROXY_ZEALOT_PLAN_FAKE,
)
from bot.openings.one_base_tempest import OneBaseTempest
from bot.openings.opening_base import OpeningBase

PATH_THRESHOLD: int = 100

SINGLE_PROXY_WORKER_OPENINGS: frozenset[str] = frozenset(
    {
        "MightBeProxyZealot",
        "ProxyZealotWithAFewProbes",
    }
)

OPENING_TO_PROXY_PLAN: dict[str, list] = {
    "ProxyZealot": PROXY_ZEALOT_PLAN,
    "ProxyZealotInMain": PROXY_ZEALOT_PLAN,
    "ProxyZealotWithAFewProbes": PROXY_ZEALOT_PLAN_LITE_A,
    "ProxyZealotWithAFewProbesMain": PROXY_ZEALOT_PLAN_LITE_B,
    "MightBeProxyZealot": PROXY_ZEALOT_PLAN_FAKE,
}


class ProxyZealot(OpeningBase):
    probe_proxy_builder: BaseCombat
    _tempest: OpeningBase
    _proxy_complete: bool
    _proxy_location: Point2
    _max_proxy_workers: int
    _primary_builder_tag: int
    _current_build_location: Point2 | None
    _proxy_plan: list
    _opening: str
    _max_probes: int
    _transitioned: bool

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self.probe_proxy_builder = ProbeProxyBuilder(ai, ai.config, ai.mediator)
        self._tempest = OneBaseTempest()
        await self._tempest.on_start(ai)
        self._max_proxy_workers = 1
        self._proxy_complete = False
        self._proxy_location = self._calculate_proxy_location()
        self._primary_builder_tag = 0
        self._current_build_location = None

        self._opening: str = self.ai.build_order_runner.chosen_opening
        self._proxy_plan = OPENING_TO_PROXY_PLAN.get(
            self._opening, PROXY_ZEALOT_PLAN_3G
        )
        self._set_max_proxy_workers()
        self._set_max_probes()
        self._transitioned = False

    @property
    def army_comp(self) -> dict[UnitTypeId, Any]:
        struct_dict = self.ai.mediator.get_own_structures_dict
        if self._opening == "MightBeProxyZealot" and [
            c for c in struct_dict[UnitTypeId.CYBERNETICSCORE] if c.is_ready
        ]:
            return {UnitTypeId.STALKER: {"proportion": 1.0, "priority": 0}}

        return {UnitTypeId.ZEALOT: {"proportion": 1.0, "priority": 0}}

    async def on_step(self) -> None:
        if proxy_probes := self._handle_proxy_probe_assignment(
            self._max_proxy_workers, self._proxy_location
        ):
            await self._handle_proxy_zealot_construction(proxy_probes)

        if not self._transitioned:
            self._transitioned = self._check_transition()
            if self._transitioned:
                await self.ai.chat_send(
                    f"Tag: {self.ai.time_formatted}_TransitionFromProxyZ"
                )

        if self._transitioned:
            await self._tempest.on_step()
        else:
            self._chrono_boosts({UnitTypeId.GATEWAY})
            macro_plan: MacroPlan = MacroPlan()
            struct_dict = self.ai.mediator.get_own_structures_dict
            if [
                r
                for r in struct_dict[UnitTypeId.ROBOTICSFACILITY]
                if r.is_ready and r.is_powered
            ] and len(
                self.ai.mediator.get_own_army_dict[UnitTypeId.WARPPRISM]
            ) + self.ai.unit_pending(
                UnitTypeId.WARPPRISM
            ) < 1:
                macro_plan.add(
                    SpawnController(
                        army_composition_dict={
                            UnitTypeId.WARPPRISM: {"proportion": 1.0, "priority": 0}
                        }
                    )
                )
            else:
                macro_plan.add(SpawnController(army_composition_dict=self.army_comp))

            if self._proxy_complete:
                macro_plan.add(AutoSupply(self.ai.start_location))
            macro_plan.add(BuildWorkers(self._max_probes))
            self.ai.register_behavior(macro_plan)

        if static_def := [
            s
            for s in self.ai.enemy_structures
            if s.type_id
            in {UnitTypeId.PHOTONCANNON, UnitTypeId.SPINECRAWLER, UnitTypeId.BUNKER}
        ]:
            target: Point2 = cy_closest_to(self._proxy_location, static_def).position
        elif self.ai.time < 240.0:
            target: Point2 = self.ai.enemy_start_locations[0]
        else:
            target: Point2 = self.attack_target
        for z in self.ai.mediator.get_own_army_dict[UnitTypeId.ZEALOT]:
            z.attack(target)

    def _set_max_proxy_workers(self) -> None:
        if self._proxy_complete:
            self._max_proxy_workers = 1
        elif (
            self.ai.time > 30.0
            and self.ai.build_order_runner.chosen_opening
            not in SINGLE_PROXY_WORKER_OPENINGS
        ):
            self._max_proxy_workers = 2

    async def _handle_proxy_zealot_construction(self, proxy_probes: Units) -> None:
        if (
            self.ai.build_order_runner.chosen_opening
            in ("ProxyZealotWithAFewProbes", "ProxyZealotWithAFewProbesMain")
            and self._proxy_complete
        ):
            self._max_proxy_workers = 0
            for probe in proxy_probes:
                self.ai.mediator.assign_role(tag=probe.tag, role=UnitRole.ATTACKING)
        if not self._primary_builder_tag and proxy_probes:
            self._primary_builder_tag = cy_closest_to(
                self._proxy_location, proxy_probes
            ).tag

        next_item_to_build: UnitTypeId | None = self._next_build_target(
            self._proxy_plan, self._proxy_location
        )
        if not next_item_to_build:
            self._proxy_complete = True
        build_location: Point2 | None = None
        if building_worker := self.ai.unit_tag_dict.get(self._primary_builder_tag):
            if (
                next_item_to_build
                and self.ai.tech_requirement_progress(next_item_to_build) >= 0.99
                and cy_distance_to_squared(
                    building_worker.position, self._proxy_location
                )
                < 144.0
            ):
                build_location = await self.ai.find_placement(
                    building=next_item_to_build, near=self._proxy_location
                )

        self.probe_proxy_builder.execute(
            proxy_probes,
            target=self._proxy_location,
            primary_builder_tag=self._primary_builder_tag,
            next_item_to_build=next_item_to_build,
            build_location=build_location,
        )

    def on_unit_destroyed(self, unit_tag: int) -> None:
        if unit_tag == self._primary_builder_tag:
            self._primary_builder_tag = 0

    def _calculate_proxy_location(self):
        if self.ai.build_order_runner.chosen_opening in (
            "ProxyZealotInMain",
            "ProxyZealotWithAFewProbesMain",
        ):
            return Point2(
                cy_towards(
                    self.ai.mediator.get_primary_nydus_enemy_main,
                    self.ai.enemy_start_locations[0],
                    2.0,
                )
            )
        if path := self.ai.mediator.find_raw_path(
            start=self.ai.mediator.get_enemy_nat,
            target=self.ai.game_info.map_center,
            grid=self.ai.mediator.get_ground_grid,
            sensitivity=1,
        ):
            if len(path) > 18:
                return Point2(path[18])
        return self.ai.mediator.get_enemy_nat

    def _set_max_probes(self):
        if self._opening in (
            "ProxyZealot",
            "ProxyZealotInMain",
            "ProxyZealotWithProbes",
        ):
            self._max_probes = 15
        else:
            self._max_probes = 22

    def _check_transition(self) -> bool:
        if self.ai.time < 220.0:
            return False

        if self.ai.supply_army > 24:
            return True

        my_army: list[Unit] = [
            u for u in self.ai.units if u.type_id != UnitTypeId.PROBE
        ]
        enemy_army: list[Unit] = [
            u for u in self.ai.enemy_units if u.type_id not in WORKER_TYPES
        ]
        sim: EngagementResult = self.ai.mediator.can_win_fight(
            own_units=my_army, enemy_units=enemy_army
        )
        if sim in LOSS_DECISIVE_OR_WORSE:
            return True

        return False
