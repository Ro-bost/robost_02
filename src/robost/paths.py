"""Project paths shared by the simulation and RL entry points."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "robost"
ROBOST_HW = ROOT / "assets" / "robost_hw"
CONFIG = ROOT / "config"
