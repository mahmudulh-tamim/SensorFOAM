"""A small, synthetic OpenFOAM reading exercise for the introductory notebooks.

The fields are analytic. The files contain only what the readers and planar
plotter use. They are not solver input decks. All lengths are in metres.
"""

from pathlib import Path

import numpy as np

from sensorfoam import SnapshotManager, SnapshotMatrixBuilder


def split(manager: SnapshotManager):
    """Train on the two outer speeds and reserve the intermediate speed."""
    ids = [
        s["snapshot_id"] for s in manager.snapshots
        if s["case_name"] in {"slow", "fast"}
    ]
    return manager.create_split(training_snapshot_ids=ids)


def matrices(manager: SnapshotManager):
    """Repeat lessons 1 and 2 with temperature followed by speed."""
    training, testing = split(manager)
    builder = SnapshotMatrixBuilder(
        fields=[{"path": "T"}, {"path": "U", "vector_mode": "magnitude"}],
        storage="memory",
    )
    return builder.build(training, "train"), builder.build(testing, "test")


def field_rmse(truth, prediction, field):
    """Root mean square error over equal-volume cells and all test times."""
    block = truth["field_layout"][field]
    rows = slice(block["start"], block["stop"])
    error = prediction["matrix"][rows] - truth["matrix"][rows]
    return np.sqrt(np.mean(error**2))


def make_channel(directory):
    """Write three fresh cases into an empty workspace and return their parent."""
    cases = Path(directory) / "cases"
    cases.mkdir()
    nx, ny = 32, 12
    dx = 1 / nx
    y, x = np.indices((ny, nx)).reshape(2, -1)
    x, y = (x + 0.5) * dx, (y + 0.5) * dx

    for name, speed in [("slow", 0.06), ("medium", 0.09), ("fast", 0.12)]:
        case = cases / name
        _write_grid(case / "constant" / "polyMesh", nx, ny, dx)
        _field(case / "0" / "Cx", x, "0 1 0 0 0 0 0")
        _field(case / "0" / "Cy", y, "0 1 0 0 0 0 0")
        _field(case / "0" / "Cz", np.zeros_like(x), "0 1 0 0 0 0 0")
        _field(case / "0" / "V", np.full_like(x, dx**3), "0 3 0 0 0 0 0")

        # A warm spot travels down the channel. Its position and intensity
        # also influence the streamwise speed, so the fields share information.
        cross = 2 * y / (ny * dx) - 1
        for t in range(1, 7):
            offset = (x - 0.12 - speed * t) / 0.12
            pulse = np.exp(-offset**2 - 3 * cross**2)
            temperature = 300 + (20 + 100 * speed) * pulse
            ux = speed * (1 - cross**2) * (1 + 0.4 * pulse)
            velocity = np.column_stack((ux, np.zeros_like(x), np.zeros_like(x)))
            _field(case / str(t) / "T", temperature, "0 0 0 1 0 0 0")
            _field(case / str(t) / "U", velocity, "0 1 -1 0 0 0 0")
    return cases


def _write(path, foam_class, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"""FoamFile
{{
    version 2.0;
    format ascii;
    class {foam_class};
    object {path.name};
}}
"""
    path.write_text(header + body, encoding="ascii")


def _field(path, values, dimensions):
    if values.ndim == 1:
        kind = "scalar"
        lines = [f"{v:.12g}" for v in values]
    else:
        kind = "vector"
        lines = [f"({x:.12g} {y:.12g} {z:.12g})" for x, y, z in values]
    body = (f"dimensions [{dimensions}];\ninternalField nonuniform List<{kind}>\n"
            f"{len(lines)}\n(\n" + "\n".join(lines) + "\n)\n;\nboundaryField\n{\n}\n")
    _write(path, f"vol{kind.title()}Field", body)


def _write_grid(directory, nx, ny, dx):
    # The xy plot only needs the vertices and quadrilaterals on one plane.
    points = [f"({i * dx} {j * dx} 0)" for j in range(ny + 1) for i in range(nx + 1)]
    faces = []
    for j in range(ny):
        for i in range(nx):
            k = j * (nx + 1) + i
            faces.append(f"4({k} {k + 1} {k + nx + 2} {k + nx + 1})")
    for name, kind, rows in [("points", "vectorField", points), ("faces", "faceList", faces)]:
        _write(directory / name, kind, f"{len(rows)}\n(\n" + "\n".join(rows) + "\n)\n")
