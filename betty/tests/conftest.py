import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uno_q_hat" / "python"))


def pytest_addoption(parser):
    parser.addoption("--live", action="store_true",
                     help="also run tests that use the real test.mosquitto.org broker")
