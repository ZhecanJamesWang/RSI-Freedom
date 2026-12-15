"""Locate the bundled protocol, case list and model configuration."""
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().with_name("configs")
WEIGHTBENCH_CASES = CONFIG_DIR / "weightbench_cases.json"
