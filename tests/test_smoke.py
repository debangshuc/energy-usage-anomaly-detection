from pathlib import Path

import pytest

from energy_anomaly import __version__
from energy_anomaly.cli import main
from energy_anomaly.config import load_config


def test_version_string():
    assert __version__ == "0.1.0"


def test_cli_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_config_loads_core_keys():
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    assert cfg["data"]["primary_home"] == 1
    assert cfg["detector"]["persistence_readings"] == 2
