import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    """The experiment config, overlaid by config/datasets/<name>.yaml when HOLYFIELD_DATASET names
    a dataset profile: its custodians replace the base ones, other sections merge one level deep."""
    with open(ROOT / "config/experiment.yaml") as f:
        cfg = yaml.safe_load(f)
    name = os.environ.get("HOLYFIELD_DATASET")
    if name:
        with open(ROOT / "config/datasets" / f"{name}.yaml") as f:
            overlay = yaml.safe_load(f)
        for key, value in overlay.items():
            if key != "custodians" and isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key] = {**cfg[key], **value}
            else:
                cfg[key] = value
    return cfg
