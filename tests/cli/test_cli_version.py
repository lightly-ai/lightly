from __future__ import annotations

import unittest

import hydra
import pytest
from hydra.experimental import compose

try:
    from hydra import initialize
except ImportError:
    from hydra.experimental import initialize  # type: ignore[assignment]

from lightly.cli.version_cli import version_cli


class TestCLIVersion(unittest.TestCase):
    def setUp(self) -> None:
        with initialize(config_path="../../lightly/cli/config", job_name="test_app"):
            self.cfg = compose(config_name="config")

    @pytest.fixture(autouse=True)
    def capture_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        self.capsys = capsys

    def test_checkpoint_created(self) -> None:
        version_cli(self.cfg)
        out, err = self.capsys.readouterr()
        assert out.startswith("lightly version")
