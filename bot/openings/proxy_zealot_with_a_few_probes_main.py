from ares import AresBot
from bot.openings.opening_base import OpeningBase
from bot.openings.probe_rush import ProbeRush
from bot.openings.proxy_zealot import ProxyZealot


class ProxyZealotWithAFewProbesMain(OpeningBase):
    _worker_rush_activated: bool
    probe_rush: OpeningBase
    proxy_zealot: OpeningBase

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._worker_rush_activated = True
        self.probe_rush = ProbeRush()
        await self.probe_rush.on_start(ai)
        self.proxy_zealot = ProxyZealot()
        await self.proxy_zealot.on_start(ai)

    async def on_step(self) -> None:
        await self.proxy_zealot.on_step()
        if self._worker_rush_activated:
            await self.probe_rush.on_step()

    def on_unit_destroyed(self, unit_tag):
        self.proxy_zealot.on_unit_destroyed(unit_tag)
