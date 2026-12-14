#!/usr/bin/env python3
"""Convert AIRBOT open-door MCAP data without rotating decoded RGB frames.

This entry point reuses the open-door converter and forces
``--no-rotate-180`` by default.  All other parsing, synchronization,
rectification, state/action construction, and LeRobot v2.1 writing behavior is
identical to ``convert_cora_airbot_open_door_mcap_to_lerobot_v21.py``.
``--mcaps-root`` is scanned recursively, so both
``root/episode.mcap`` and ``root/episode_dir/episode.mcap`` layouts are
supported (including deeper directory trees).
Pass ``--rotate-180`` explicitly if a particular input batch still needs the
legacy orientation correction.

  python scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21_no_rotate.py
  \
    --mcaps-root /path/to/data_root \
    --output-root /path/to/output \
    --overwrite
    --no-rotate-180

"""

from __future__ import annotations

import sys

from convert_cora_airbot_open_door_mcap_to_lerobot_v21 import main as _convert_main


def main() -> None:
    if "--rotate-180" not in sys.argv[1:] and "--no-rotate-180" not in sys.argv[1:]:
        sys.argv.append("--no-rotate-180")
    _convert_main()


if __name__ == "__main__":
    main()
