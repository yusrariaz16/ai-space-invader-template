import argparse
import asyncio
import logging
from typing import Any

from agents.base_agent import BaseAgent

WIDTH = 11
DANGER_HEIGHT = 4.0
DANGER_WIDTH = 1.5
AIM_WIDTH = 0.5

WEST = {"action": "move", "direction": "WEST"}
EAST = {"action": "move", "direction": "EAST"}
SHOOT = {"action": "shoot"}


class SimplePolicy:
    def reset(self) -> None:
        pass

    def act(self, state: dict[str, Any]) -> dict[str, Any] | None:
        if not state or state.get("game_over"):
            return None
        px = float(state["player_x"])
        aliens = state.get("aliens", [])

        threats = [
            a for a in aliens if a["is_diving"] and a["y"] < DANGER_HEIGHT and abs(a["x"] - px) < DANGER_WIDTH
        ]
        if threats:
            threat = min(threats, key=lambda a: a["y"])
            go_west = threat["x"] >= px
            if go_west and px <= 0:
                go_west = False
            elif not go_west and px >= WIDTH - 1:
                go_west = True
            return WEST if go_west else EAST

        if SHOOT in state.get("valid_actions", []) and any(abs(a["x"] - px) < AIM_WIDTH for a in aliens):
            return SHOOT

        if aliens:
            target = min(aliens, key=lambda a: abs(a["x"] - px))["x"]
            if target > px + AIM_WIDTH:
                return EAST
            if target < px - AIM_WIDTH:
                return WEST
        return None


class SimpleAgent(BaseAgent):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.policy = SimplePolicy()

    async def deliberate(self) -> dict[str, Any] | None:
        if not self.current_state:
            return None
        return self.policy.act(self.current_state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple scripted baseline agent")
    parser.add_argument("--uri", "-u", type=str, default="ws://localhost:8765/ws", help="Server WebSocket URI")
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    asyncio.run(SimpleAgent(server_uri=args.uri).run())
