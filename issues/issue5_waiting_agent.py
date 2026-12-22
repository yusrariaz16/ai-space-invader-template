"""Issue 5: an agent that connects while another one is playing is never let in.

Only one player is supported, so the second agent has to wait. But when the
first agent leaves, the server does not give the free place to the waiting one:
it stays connected and the game never starts, even after pressing Start.

Run from the repository root, with a fresh server in another terminal:
    python3 -m server.server --seed 42
    python3 -m issues.issue5_waiting_agent [--uri ws://localhost:8765/ws]
"""
import argparse
import asyncio
import contextlib
import json

import websockets


async def aliens_move(ws, seconds: float = 1.0) -> bool:
    """Listen for a while; True when the aliens moved, so the game is running."""
    seen = []
    with contextlib.suppress(asyncio.TimeoutError):
        async with asyncio.timeout(seconds):
            async for message in ws:
                data = json.loads(message)
                if "aliens" in data:
                    seen.append(json.dumps(data["aliens"]))
    return len(set(seen)) > 1


async def main(uri: str) -> None:
    async with websockets.connect(uri) as first, websockets.connect(uri) as second:
        await first.send(json.dumps({"client": "agent"}))
        print("first agent alone,       game running:", await aliens_move(first))
        await second.send(json.dumps({"client": "agent"}))
        await asyncio.sleep(0.3)
        await first.close()
        await asyncio.sleep(0.3)
        await aliens_move(second, 0.5)  # drop the messages sent before the first agent left
        print("first left, second waits, game running:", await aliens_move(second))
        async with websockets.connect(uri) as viewer:
            await viewer.send(json.dumps({"client": "frontend"}))
            await viewer.send(json.dumps({"action": "start"}))
            print("after pressing Start,    game running:", await aliens_move(second))
        await second.close()
        await asyncio.sleep(0.3)
    async with websockets.connect(uri) as again:
        await again.send(json.dumps({"client": "agent"}))
        print("second agent reconnects, game running:", await aliens_move(again))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default="ws://localhost:8765/ws")
    asyncio.run(main(parser.parse_args().uri))
