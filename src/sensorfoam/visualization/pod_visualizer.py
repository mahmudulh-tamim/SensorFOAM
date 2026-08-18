"""POD calculation plus reusable 2-D POD-mode visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..decomposition.pod import PODCalculator
from ..snapshots.snapshot_manager import SnapshotManager
from .visualization import MeshVisualizer2D


class PODModePlotter(PODCalculator, MeshVisualizer2D):
    """Compute volume-weighted POD and plot its spatial modes."""

    def __init__(
        self,
        snapshot_manager: SnapshotManager,
        mesh_result: dict[str, object],
        number_of_modes: int,
        center: bool = False,
        scale_fields: bool = False,
        norm: str = "weighted_l2",
        zero_tolerance: float = 1e-14,
        orientation: str = "yz",
        regions: list[str | None] | None = None,
        save_plots: bool = True,
        show_plots: bool = False,
        font_size: int = 12,
        theme: str = "default",
        output_directory: str | Path = "plots",
        geometry_mask_resolution: int = 1000,
        geometry_mask_distance_squared: float = 0.001,
    ) -> None:
        PODCalculator.__init__(
            self,
            number_of_modes=number_of_modes,
            center=center,
            scale_fields=scale_fields,
            norm=norm,
            zero_tolerance=zero_tolerance,
        )

        MeshVisualizer2D.__init__(
            self,
            snapshot_manager=snapshot_manager,
            mesh_result=mesh_result,
            orientation=orientation,
            regions=regions,
            save_plots=save_plots,
            show_plots=show_plots,
            font_size=font_size,
            theme=theme,
            output_directory=output_directory,
            geometry_mask_resolution=geometry_mask_resolution,
            geometry_mask_distance_squared=geometry_mask_distance_squared,
        )

        # Keep an immutable reference layout for checking the result used by POD.
        self._visualization_field_layout = {
            field: dict(layout)
            for field, layout in mesh_result["field_layout"].items()
        }

    def fit(self, training_result: dict[str, object]) -> dict[str, object]:
        """Run POD and verify compatibility with the visualization mesh layout."""
        summary = PODCalculator.fit(self, training_result)

        if list(self.field_layout) != list(self._visualization_field_layout):
            raise ValueError("POD training_result and visualization field ordering differ.")

        for field_path in self.field_layout:
            training_info = self.field_layout[field_path]
            visualization_info = self._visualization_field_layout[field_path]
            for key in (
                "start",
                "stop",
                "field_type",
                "vector_mode",
                "number_of_cells",
                "region",
            ):
                if training_info.get(key) != visualization_info.get(key):
                    raise ValueError(
                        "POD training_result and visualization layout differ for "
                        f"{field_path!r}, key {key!r}."
                    )

        return summary

    def plot_modes(
        self,
        field_path: str,
        rank: int | None = None,
        show_mesh_edges: bool = False,
        save: bool | None = None,
        show: bool | None = None,
    ) -> None:
        """Plot POD modes 1 through ``rank`` for one scalar/magnitude field."""
        if self.pod_modes is None:
            raise RuntimeError("Call fit(training_result) before plotting POD modes.")

        mode_count = self.number_of_modes if rank is None else rank
        if not isinstance(mode_count, int) or isinstance(mode_count, bool):
            raise ValueError("rank must be an integer when supplied.")
        if not 1 <= mode_count <= self.number_of_modes:
            raise ValueError(f"rank must be in [1, {self.number_of_modes}].")

        info = self._field_info(field_path)
        start = int(info["start"])
        stop = int(info["stop"])
        field_modes = self.pod_modes[start:stop, :mode_count]

        columns = int(np.ceil(np.sqrt(mode_count)))
        rows = int(np.ceil(mode_count / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4 * rows))
        axes_flat = np.atleast_1d(axes).flatten()

        for mode_index in range(mode_count):
            self._plot_scalar_field(
                axes_flat[mode_index],
                field_modes[:, mode_index],
                field_path,
                f"POD Mode {mode_index + 1}",
                show_mesh_edges=show_mesh_edges,
            )

        for unused_index in range(mode_count, len(axes_flat)):
            axes_flat[unused_index].set_visible(False)

        fig.suptitle(
            f"POD modes: {self.field_label(field_path)}",
            fontsize=self.font_size + 2,
        )
        fig.tight_layout()

        field_name = field_path.replace("/", "_")
        save_path = (
            self.output_directory
            / "pod_modes"
            / f"POD_{field_name}_modes_1_to_{mode_count}"
        )
        self._finish_figure(fig, save_path, show=show, save=save)
