"""Show that the neuro agent never uses the game's code.

The agent runs in its own process, where importing any `server` module or
opening any file inside `server/` is blocked (it would raise an error and stop
the agent). It then plays a live game through the real server, receiving only
the normal state messages, until 15 waves are cleared or the game is over.

Run (two terminals):
    python3 -m server.server --seed 1001
    python3 -m evaluation.check_no_game_code [--uri ws://localhost:8765/ws] [--waves 15]
"""

import argparse
import asyncio
import os
import sys

SERVER_DIR = os.path.abspath("server")
attempts: list[tuple[str, str]] = []


class BlockServerImports:
    def find_spec(self, name, path=None, target=None):  # noqa: ANN001, ANN201
        if name == "server" or name.startswith("server."):
            attempts.append(("import", name))
            raise ImportError(f"BLOCKED: import of {name}")
        return None


def block_server_files(event: str, args: tuple) -> None:
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.abspath(os.fsdecode(args[0]))
        if path.startswith(SERVER_DIR):
            attempts.append(("open", path))
            raise PermissionError(f"BLOCKED: open of {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uri", default="ws://localhost:8765/ws")
    parser.add_argument("--waves", type=int, default=15)
    parser.add_argument("--weights", default="results/neuro_weights.npz")
    args = parser.parse_args()

    sys.meta_path.insert(0, BlockServerImports())
    sys.addaudithook(block_server_files)
    from agents.neuro_agent import NeuroAgent, load_weights

    loaded = [m for m in sys.modules if m == "server" or m.startswith("server.")]
    print(f"game modules loaded in the agent's process: {loaded or 'none'}")

    class CheckedAgent(NeuroAgent):
        async def deliberate(self):  # noqa: ANN202
            s = self.current_state or {}
            if s.get("wave", 0) > args.waves or s.get("game_over"):
                print(f"waves cleared: {s.get('wave', 1) - 1}, lives left: {s.get('lives')}, "
                      f"score: {s.get('score')}, attempts to reach the game code: {len(attempts)}")
                sys.exit(0)
            return await super().deliberate()

    asyncio.run(CheckedAgent(server_uri=args.uri, weights=load_weights(args.weights)).run())


if __name__ == "__main__":
    main()
