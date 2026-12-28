#!/usr/bin/env python3
"""Run the 28×28 proportional-capacity manifest with the unchanged replay engine."""
import pathlib
import resolution_replay as replay
replay.MANIFEST = pathlib.Path(__file__).with_name("resolution-scaled28-manifest.json")
if __name__ == "__main__":
    replay.main()
