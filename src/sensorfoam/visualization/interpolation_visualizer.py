"""2-D visualization for fitted SensorFOAM GEIM and DGEIM models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..snapshots.snapshot_manager import SnapshotManager
from ..snapshots.snapshot_matrix_builder import read_snapshot_matrix
from .visualization import MeshVisualizer2D


class GEIMDGEIMVisualizer2D(MeshVisualizer2D):
    """Plot GEIM/DGEIM reconstructions, bases, and sensor locations.

    Parameters
    ----------
    snapshot_manager:
        The SensorFOAM manager for the same case collection.  The parent class
        obtains one representative OpenFOAM ``case_path`` from it for exact mesh
        edge rendering.
    mesh_result:
        A compatible ``SnapshotMatrixBuilder.build`` result, typically the
        testing result used for reconstruction.
    algorithm:
        A fitted DGEIM object, a GEIMReconstructor, or the summary dictionary
        returned by ``GEIMTrainer.fit``.
    """

    def __init__(
        self,
        snapshot_manager: SnapshotManager,
        mesh_result: dict[str, object],
        algorithm: Any,
        orientation: str = "yz",
        regions: list[str | None] | None = None,
        save_plots: bool = True,
        show_plots: bool = False,
        font_size: int = 12,
        theme: str = "default",
        output_directory: str | Path = "plots",
        algorithm_name: str | None = None,
        geometry_mask_resolution: int = 1000,
        geometry_mask_distance_squared: float = 0.001,
    ) -> None:
        super().__init__(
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

        self.algorithm = algorithm
        self.model_path: Path | None = None
        self.basis_matrix: np.ndarray | None = None
        self.sensor_field_paths: list[str] = []
        self.sensor_local_indices = np.empty(0, dtype=int)
        self.sensor_coordinates = np.empty((0, 3), dtype=float)
        self.trained_rank = 0
        self.algorithm_field_layout: dict[str, dict[str, object]] | None = None

        self._load_algorithm_metadata()
        self.algorithm_name = algorithm_name or self._default_algorithm_name()
        self._validate_algorithm_layout()

    def _default_algorithm_name(self) -> str:
        class_name = type(self.algorithm).__name__.upper()
        return "DGEIM" if "DGEIM" in class_name else "GEIM"

    def _load_algorithm_metadata(self) -> None:
        """Expose one common basis/sensor interface for GEIM and DGEIM."""
        # Fitted DGEIM keeps its basis and sensor metadata in memory.
        if (
            hasattr(self.algorithm, "basis_matrix")
            and getattr(self.algorithm, "basis_matrix") is not None
            and hasattr(self.algorithm, "sensor_field_paths")
        ):
            self.basis_matrix = np.asarray(self.algorithm.basis_matrix, dtype=float)
            self.sensor_field_paths = list(self.algorithm.sensor_field_paths)
            self.sensor_local_indices = np.asarray(
                self.algorithm.sensor_local_indices,
                dtype=int,
            )
            self.sensor_coordinates = np.asarray(
                self.algorithm.sensor_coordinates,
                dtype=float,
            )
            self.trained_rank = int(
                getattr(self.algorithm, "rank", self.basis_matrix.shape[1])
            )
            self.algorithm_field_layout = {
                field: dict(layout)
                for field, layout in getattr(self.algorithm, "field_layout", {}).items()
            }
            self._validate_sensor_metadata()
            return

        # GEIMTrainer.fit summary.
        if isinstance(self.algorithm, dict) and "model_path" in self.algorithm:
            self.model_path = Path(self.algorithm["model_path"])
            self._load_geim_hdf5_metadata()
            return

        # GEIMReconstructor.
        if hasattr(self.algorithm, "model_path"):
            self.model_path = Path(self.algorithm.model_path)
            self._load_geim_hdf5_metadata()
            return

        raise TypeError(
            "algorithm must be a fitted DGEIM object, GEIMReconstructor, "
            "or GEIMTrainer.fit summary dictionary."
        )

    def _load_geim_hdf5_metadata(self) -> None:
        if self.model_path is None or not self.model_path.is_file():
            raise FileNotFoundError(f"GEIM model does not exist: {self.model_path}")

        with h5py.File(self.model_path, "r") as model:
            self.trained_rank = int(model.attrs["trained_rank"])
            self.algorithm_field_layout = json.loads(model.attrs["field_layout_json"])
            self.sensor_local_indices = np.asarray(
                model["sensor_local_indices"][:],
                dtype=int,
            )
            self.sensor_coordinates = np.asarray(
                model["sensor_coordinates"][:],
                dtype=float,
            )
            self.sensor_field_paths = [
                value.decode() if isinstance(value, bytes) else str(value)
                for value in model["sensor_field_paths"][:]
            ]

        self._validate_sensor_metadata()

    def _validate_sensor_metadata(self) -> None:
        count = len(self.sensor_field_paths)
        if self.sensor_local_indices.shape != (count,):
            raise ValueError("sensor_local_indices does not align with sensor_field_paths.")
        if self.sensor_coordinates.shape != (count, 3):
            raise ValueError("sensor_coordinates must have shape (number_of_sensors, 3).")
        if self.trained_rank < 1 or count < self.trained_rank:
            raise ValueError("Sensor metadata does not contain the trained rank.")

    def _validate_algorithm_layout(self) -> None:
        if not self.algorithm_field_layout:
            return

        if list(self.algorithm_field_layout) != list(self.field_layout):
            raise ValueError("Algorithm and mesh_result field ordering differ.")

        for field_path in self.field_layout:
            algorithm_info = self.algorithm_field_layout[field_path]
            mesh_info = self.field_layout[field_path]
            for key in (
                "start",
                "stop",
                "field_type",
                "vector_mode",
                "number_of_cells",
                "region",
            ):
                if algorithm_info.get(key) != mesh_info.get(key):
                    raise ValueError(
                        "Algorithm and mesh_result layouts differ for "
                        f"{field_path!r}, key {key!r}."
                    )

    def _basis_columns(self, rank: int) -> np.ndarray:
        if not isinstance(rank, int) or isinstance(rank, bool):
            raise ValueError("rank must be an integer.")
        if not 1 <= rank <= self.trained_rank:
            raise ValueError(f"rank must be in [1, {self.trained_rank}].")

        if self.basis_matrix is not None:
            return self.basis_matrix[:, :rank]

        if self.model_path is None:
            raise RuntimeError("No GEIM model path is available for basis reading.")

        with h5py.File(self.model_path, "r") as model:
            return np.asarray(model["basis_matrix"][:, :rank], dtype=float)

    def _field_block_from_result(
        self,
        result: dict[str, object],
        field_path: str,
        snapshot_index: int,
    ) -> np.ndarray:
        info = self._field_info(field_path)
        start = int(info["start"])
        stop = int(info["stop"])

        if result.get("storage") in {"memory", "hdf5"}:
            values = read_snapshot_matrix(
                result,
                rows=slice(start, stop),
                columns=snapshot_index,
            )
            return np.asarray(values, dtype=float).reshape(-1)

        # DGEIM.reconstruct returns a compact dictionary containing matrix.
        if "matrix" in result:
            matrix = np.asarray(result["matrix"], dtype=float)
            if matrix.ndim != 2:
                raise ValueError("reconstruction_result['matrix'] must be two-dimensional.")
            if not 0 <= snapshot_index < matrix.shape[1]:
                raise IndexError("snapshot index is outside the reconstruction matrix.")
            return np.asarray(matrix[start:stop, snapshot_index], dtype=float).reshape(-1)

        raise ValueError(
            "result must be a SnapshotMatrixBuilder result or contain a 2-D 'matrix'."
        )

    @staticmethod
    def _snapshot_index(
        truth_result: dict[str, object],
        snapshot: int | str,
    ) -> int:
        snapshot_ids = list(truth_result["snapshot_ids"])

        if isinstance(snapshot, int) and not isinstance(snapshot, bool):
            if not 0 <= snapshot < len(snapshot_ids):
                raise IndexError("snapshot index is outside the testing snapshot range.")
            return snapshot

        if isinstance(snapshot, str):
            if snapshot not in snapshot_ids:
                raise ValueError(f"Snapshot ID {snapshot!r} is not present in truth_result.")
            return snapshot_ids.index(snapshot)

        raise ValueError("snapshot must be an integer column index or snapshot ID string.")

    def plot_reconstruction(
        self,
        truth_result: dict[str, object],
        reconstruction_result: dict[str, object],
        field_path: str,
        snapshot: int | str,
        rank: int | None = None,
        show_mesh_edges: bool = False,
        save: bool | None = None,
        show: bool | None = None,
    ) -> None:
        """Plot True | Absolute Error | Reconstruction from left to right."""
        snapshot_index = self._snapshot_index(truth_result, snapshot)
        snapshot_id = str(truth_result["snapshot_ids"][snapshot_index])

        if "snapshot_ids" in reconstruction_result:
            if list(reconstruction_result["snapshot_ids"]) != list(truth_result["snapshot_ids"]):
                raise ValueError("Reconstruction and truth snapshot ordering differ.")

        true_values = self._field_block_from_result(
            truth_result, field_path, snapshot_index
        )
        reconstructed_values = self._field_block_from_result(
            reconstruction_result, field_path, snapshot_index
        )
        if reconstructed_values.shape != true_values.shape:
            raise ValueError("True and reconstructed field blocks have different shapes.")

        absolute_error = np.abs(reconstructed_values - true_values)

        # True and reconstruction use one shared scale to make their spatial
        # comparison visually meaningful.  Error keeps its own nonnegative scale.
        shared_min = float(min(np.min(true_values), np.min(reconstructed_values)))
        shared_max = float(max(np.max(true_values), np.max(reconstructed_values)))

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        self._plot_scalar_field(
            axes[0],
            true_values,
            field_path,
            "(a) True",
            show_mesh_edges=show_mesh_edges,
            value_limits=(shared_min, shared_max),
        )
        self._plot_scalar_field(
            axes[1],
            absolute_error,
            field_path,
            "(b) Absolute Error",
            cmap="cividis",
            show_mesh_edges=show_mesh_edges,
        )
        self._plot_scalar_field(
            axes[2],
            reconstructed_values,
            field_path,
            "(c) Reconstruction",
            show_mesh_edges=show_mesh_edges,
            value_limits=(shared_min, shared_max),
        )

        rank_text = "" if rank is None else f", rank {rank}"
        fig.suptitle(
            f"{self.algorithm_name}: {self.field_label(field_path)}, "
            f"snapshot {snapshot_id}{rank_text}",
            fontsize=self.font_size + 2,
        )
        fig.tight_layout()

        field_name = field_path.replace("/", "_")
        safe_snapshot = snapshot_id.replace("/", "_")
        rank_suffix = "" if rank is None else f"_rank_{rank}"
        save_path = (
            self.output_directory
            / "reconstructions"
            / f"{self.algorithm_name}_{field_name}_{safe_snapshot}{rank_suffix}"
        )
        self._finish_figure(fig, save_path, show=show, save=save)

    def plot_basis(
        self,
        field_path: str,
        rank: int,
        show_sensors: bool = False,
        show_mesh_edges: bool = False,
        save: bool | None = None,
        show: bool | None = None,
    ) -> None:
        """Plot basis functions 1 through ``rank`` for one field."""
        basis = self._basis_columns(rank)
        info = self._field_info(field_path)
        start = int(info["start"])
        stop = int(info["stop"])
        field_basis = basis[start:stop, :]

        columns = int(np.ceil(np.sqrt(rank)))
        rows = int(np.ceil(rank / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4 * rows))
        axes_flat = np.atleast_1d(axes).flatten()

        for mode_index in range(rank):
            ax = axes_flat[mode_index]
            self._plot_scalar_field(
                ax,
                field_basis[:, mode_index],
                field_path,
                f"Basis {mode_index + 1}",
                show_mesh_edges=show_mesh_edges,
            )
            if show_sensors:
                self._scatter_sensors_on_axis(
                    ax,
                    field_path=field_path,
                    rank=rank,
                )

        for unused_index in range(rank, len(axes_flat)):
            axes_flat[unused_index].set_visible(False)

        fig.suptitle(
            f"{self.algorithm_name} basis: {self.field_label(field_path)}",
            fontsize=self.font_size + 2,
        )
        fig.tight_layout()

        field_name = field_path.replace("/", "_")
        save_path = (
            self.output_directory
            / "bases"
            / f"{self.algorithm_name}_{field_name}_basis_1_to_{rank}"
        )
        self._finish_figure(fig, save_path, show=show, save=save)

    def _selected_sensor_indices(self, rank: int | None) -> range:
        sensor_count = len(self.sensor_field_paths)
        selected_rank = sensor_count if rank is None else rank

        if not isinstance(selected_rank, int) or isinstance(selected_rank, bool):
            raise ValueError("rank must be an integer when supplied.")
        if not 1 <= selected_rank <= sensor_count:
            raise ValueError(f"rank must be in [1, {sensor_count}].")
        return range(selected_rank)

    def _sensor_dataframe(
        self,
        region: str | None,
        rank: int | None,
        field_path: str | None = None,
        include_all_regions: bool = False,
    ) -> pd.DataFrame:
        """Create the small table used by the seaborn sensor plot.

        Parameters
        ----------
        region:
            Region whose mesh is being used as the plot background.
        rank:
            Use sensors selected up to this rank. ``None`` uses every sensor.
        field_path:
            Optional exact field filter. This is used when sensors are overlaid
            on a basis plot for one field.
        include_all_regions:
            If ``False`` (default), include only sensors whose measured field
            belongs to ``region``. If ``True``, include sensors from every field
            region and project all of their physical coordinates onto the chosen
            background mesh.
        """
        if not isinstance(include_all_regions, bool):
            raise ValueError("include_all_regions must be a Boolean value.")
        rows: list[dict[str, object]] = []

        for sensor_index in self._selected_sensor_indices(rank):
            sensor_field = self.sensor_field_paths[sensor_index]
            sensor_region = self._field_region(sensor_field)

            if not include_all_regions and sensor_region != region:
                continue
            if field_path is not None and sensor_field != field_path:
                continue

            coordinate = self.sensor_coordinates[sensor_index]
            rows.append(
                {
                    self.first_axis: float(coordinate[self.first_axis_column]),
                    self.second_axis: float(coordinate[self.second_axis_column]),
                    "category": self.field_label(sensor_field),
                    "sensor_number": sensor_index + 1,
                }
            )

        return pd.DataFrame(
            rows,
            columns=[
                self.first_axis,
                self.second_axis,
                "category",
                "sensor_number",
            ],
        )

    @staticmethod
    def _sensor_style_maps(
        sensor_dataframe: pd.DataFrame,
    ) -> tuple[dict[str, str], dict[str, object]]:
        if sensor_dataframe.empty:
            return {}, {}

        all_cats = sensor_dataframe["category"].unique()
        all_cats.sort()

        available_markers = ["p", "h", "d", "o", "<", "X", "P"]
        markers_dict = {
            cat: available_markers[i % len(available_markers)]
            for i, cat in enumerate(all_cats)
        }

        available_colors = sns.color_palette("tab10", len(all_cats))
        colors_dict = {
            cat: available_colors[i % len(available_colors)]
            for i, cat in enumerate(all_cats)
        }
        return markers_dict, colors_dict

    def _scatter_sensor_dataframe(
        self,
        ax: plt.Axes,
        sensor_dataframe: pd.DataFrame,
        legend: bool,
    ) -> None:
        """Scatter sensors using the same seaborn pattern as the old notebook."""
        if sensor_dataframe.empty:
            return

        markers_dict, colors_dict = self._sensor_style_maps(sensor_dataframe)

        sns.scatterplot(
            data=sensor_dataframe,
            x=self.first_axis,
            y=self.second_axis,
            hue="category",
            style="category",
            markers=markers_dict,
            palette=colors_dict,
            s=40,
            ax=ax,
            legend=legend,
        )

        for _, sensor in sensor_dataframe.iterrows():
            ax.annotate(
                f"{int(sensor['sensor_number'])}",
                (sensor[self.first_axis], sensor[self.second_axis]),
                xytext=(-3, -9),
                textcoords="offset points",
                fontsize=max(self.font_size - 3, 1),
            )

    def _scatter_sensors_on_axis(
        self,
        ax: plt.Axes,
        field_path: str | None = None,
        region: str | None = None,
        rank: int | None = None,
    ) -> None:
        if region is None and field_path is not None:
            region = self._field_region(field_path)

        sensor_dataframe = self._sensor_dataframe(
            region=region,
            rank=rank,
            field_path=field_path,
            include_all_regions=False,
        )
        self._scatter_sensor_dataframe(ax, sensor_dataframe, legend=False)

    def plot_sensor_locations(
        self,
        region: str | None,
        rank: int | None = None,
        include_all_regions: bool = False,
        save: bool | None = None,
        show: bool | None = None,
    ) -> None:
        """Plot numbered sensor locations over one exact OpenFOAM region mesh.

        By default, only sensors whose measured field belongs to ``region`` are
        shown. Set ``include_all_regions=True`` to draw every selected sensor on
        the chosen region mesh using the sensors' physical coordinates.
        """
        if region not in self.MyMeshVisu:
            raise ValueError(f"Region {region!r} was not prepared at initialization.")
        if not isinstance(include_all_regions, bool):
            raise ValueError("include_all_regions must be a Boolean value.")

        sensor_dataframe = self._sensor_dataframe(
            region=region,
            rank=rank,
            include_all_regions=include_all_regions,
        )

        # A little extra vertical room is reserved for the legend above the axes.
        fig, ax = plt.subplots(figsize=(6, 5), dpi=600)

        # Common mesh visualization belongs to the parent class.
        self._plot_geometry_background(ax, region)

        if sensor_dataframe.empty:
            message = (
                "No selected sensors"
                if include_all_regions
                else "No selected sensors in this region"
            )
            ax.text(
                0.5,
                0.5,
                message,
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        else:
            self._scatter_sensor_dataframe(ax, sensor_dataframe, legend=True)

            # Seaborn creates the legend inside the axes. Move it to a reserved
            # figure-level area above the plotting box, matching the old notebook
            # layout but without covering the mesh.
            handles, labels = ax.get_legend_handles_labels()
            axes_legend = ax.get_legend()
            if axes_legend is not None:
                axes_legend.remove()

            # Keep one handle per label in case Matplotlib/Seaborn emits repeats.
            unique_by_label = dict(zip(labels, handles))
            labels = list(unique_by_label.keys())
            handles = list(unique_by_label.values())

            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.98),
                ncol=min(len(labels), 5),
                frameon=True,
                title="Sensor Type",
                fontsize=self.font_size,
                title_fontsize=self.font_size,
                handlelength=0.70,
                handletextpad=0.3,
                columnspacing=1.5,
            )

        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.05)
        ax.autoscale_view()

        rank_text = len(self.sensor_field_paths) if rank is None else rank

        # Reserve the upper portion of the figure for the external legend.
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))

        region_name = "default" if region is None else str(region)
        scope_suffix = "all_regions" if include_all_regions else "region_only"
        save_path = (
            self.output_directory
            / "sensors"
            / f"Sensor_Locations_{self.algorithm_name}_{region_name}_rank_{rank_text}_{scope_suffix}"
        )
        self._finish_figure(fig, save_path, show=show, save=save)
