"""Issue 2: an agent can move several cells in one frame.

The rules say one cell per action, but the server applies every message it
receives, with no limit per tick. Sending 10 moves at once teleports the ship.

Run from the repository root, with the game server already running:
    python3 -m server.server --seed 42
    python3 -m issues.issue2_move_spam [--uri ws://localhost:8765/ws]
"""
import argparse
import asyncio
import json

import websockets


async def main(uri: str) -> None:
    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps({"client": "agent"}))
        frame = 0
        x0 = None
        async for message in ws:
            data = json.loads(message)
            if data.get("type") != "update":
                continue
            frame += 1
            if frame == 3:
                x0 = data["player_x"]
                for _ in range(10):
                    await ws.send(json.dumps({"action": "move", "direction": "EAST"}))
            elif frame == 4:
                print(f"player_x {x0} -> {data['player_x']} in one frame (rule: 1 cell per action)")
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="ws://localhost:8765/ws")
    asyncio.run(main(parser.parse_args().uri))
