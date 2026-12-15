"""Generate the same small OpenFOAM cases used in the introductory notebooks."""

import pytest

from examples.channel import make_channel
from sensorfoam import SnapshotManager


@pytest.fixture(scope="session")
def channel(tmp_path_factory):
    """Create the files once. Each matrix builder reads them without modification."""
    return SnapshotManager(make_channel(tmp_path_factory.mktemp("channel")))
