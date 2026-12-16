#!/usr/bin/env python3
"""Launch the StrikeBench v1 Web UI and Tactical Replay Inspector."""

import sys

from cs2rl.strikebench.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main(["--serve", *sys.argv[1:]]))
