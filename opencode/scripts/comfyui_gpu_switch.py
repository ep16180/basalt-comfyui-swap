#!/usr/bin/env python3
"""Compatibility wrapper for the portable ComfyUI Bridge CLI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))

from comfyui_bridge import main


if __name__ == "__main__":
    main()
