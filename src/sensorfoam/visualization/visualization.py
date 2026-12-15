"""Reusable 2-D mesh visualization utilities for SensorFOAM.

The base class in this module owns only information that is common to every
visualization:

* the SensorFOAM ``SnapshotManager`` (used to locate one original OpenFOAM case),
* mesh centroids and field layout from a ``SnapshotMatrixBuilder.build`` result,
* the 2-D plotting orientation, and
* common Matplotlib styling and file output.

It knows nothing about GEIM, DGEIM, POD modes, or sensor-selection algorithms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fluidfoam as ff
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation

from ..snapshots.snapshot_manager import SnapshotManager


class MeshVisualizer2D:
    """Common 2-D OpenFOAM mesh visualization for SensorFOAM objects.

    Parameters
    ----------
    snapshot_manager:
        Existing :class:`SnapshotManager` used for the same case collection.
        All cases are assumed to share the mesh.  The first catalogued snapshot
        supplies one original ``case_path`` to ``fluidfoam.MeshVisu``.
    mesh_result:
        A dictionary returned by ``SnapshotMatrixBuilder.build``.  Only its
        ``mesh`` and ``field_layout`` entries are used by this base class.
    orientation:
        Projection plane: ``"xy"``, ``"yz"``, or ``"zx"``.
    regions:
        Regions to prepare.  ``None`` prepares every region present in
        ``mesh_result["mesh"]``.
    save_plots, show_plots:
        Default behavior for child plotting methods.
    font_size:
        Base font size.
    theme:
        ``"default"``, ``"off_white"``, or ``"dark"``.
    output_directory:
        Base directory used by child classes when saving figures.
    geometry_mask_resolution:
        Number of points used along each axis of the regular grid on which the
        2-D geometry mask is constructed.  The default 1000 matches the dense
        grid used by the historical plotting code.
    geometry_mask_distance_squared:
        Fixed squared-distance threshold used by the historical paper plotting
        code.  A regular-grid point belongs to the 2-D geometry when its squared
        distance to at least one projected cell centroid is less than this value.
        The default ``0.001`` reproduces the legacy MSFR visualization mask.
    """

    _AXIS_TO_COLUMN = {"x": 0, "y": 1, "z": 2}

    def __init__(
        self,
        snapshot_manager: SnapshotManager,
        mesh_result: dict[str, object],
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
        if not isinstance(snapshot_manager, SnapshotManager):
            raise ValueError("snapshot_manager must be a SensorFOAM SnapshotManager.")
        if not snapshot_manager.snapshots:
            raise ValueError("snapshot_manager contains no snapshots.")
        if not isinstance(mesh_result, dict):
            raise ValueError("mesh_result must be a SnapshotMatrixBuilder result dictionary.")

        required_keys = {"mesh", "field_layout"}
        missing = sorted(required_keys.difference(mesh_result))
        if missing:
            raise ValueError(f"mesh_result is missing required keys: {missing}.")

        if orientation not in {"xy", "yz", "zx"}:
            raise ValueError("orientation must be 'xy', 'yz', or 'zx'.")
        if not isinstance(save_plots, bool) or not isinstance(show_plots, bool):
            raise ValueError("save_plots and show_plots must be Boolean values.")
        if not isinstance(font_size, int) or isinstance(font_size, bool) or font_size < 1:
            raise ValueError("font_size must be a positive integer.")
        if theme not in {"default", "off_white", "dark"}:
            raise ValueError("theme must be 'default', 'off_white', or 'dark'.")
        if (
            not isinstance(geometry_mask_resolution, int)
            or isinstance(geometry_mask_resolution, bool)
            or geometry_mask_resolution < 50
        ):
            raise ValueError("geometry_mask_resolution must be an integer at least 50.")
        if (
            not np.isfinite(geometry_mask_distance_squared)
            or geometry_mask_distance_squared <= 0.0
        ):
            raise ValueError(
                "geometry_mask_distance_squared must be finite and positive."
            )

        self.snapshot_manager = snapshot_manager
        self.mesh_result = mesh_result
        self.mesh = mesh_result["mesh"]
        self.field_layout = mesh_result["field_layout"]

        if not isinstance(self.mesh, dict) or not self.mesh:
            raise ValueError("mesh_result['mesh'] must be a nonempty dictionary.")
        if not isinstance(self.field_layout, dict) or not self.field_layout:
            raise ValueError("mesh_result['field_layout'] must be a nonempty dictionary.")

        # Every SnapshotManager snapshot already contains the original case path.
        # Because this project uses one common mesh, one representative case is
        # sufficient for fluidfoam.MeshVisu to recover the exact cell edges.
        first_snapshot = self.snapshot_manager.snapshots[0]
        case_path = first_snapshot.get("case_path")
        if not isinstance(case_path, Path):
            raise ValueError("snapshot_manager snapshot 'case_path' must be a pathlib.Path.")
        if not case_path.is_dir():
            raise FileNotFoundError(f"Representative OpenFOAM case does not exist: {case_path}")
        self.representative_case_path = case_path

        self.orientation = orientation
        self.first_axis = orientation[0]
        self.second_axis = orientation[1]
        self.first_axis_column = self._AXIS_TO_COLUMN[self.first_axis]
        self.second_axis_column = self._AXIS_TO_COLUMN[self.second_axis]

        self.save_plots = save_plots
        self.show_plots = show_plots
        self.font_size = font_size
        self.theme = theme
        self.output_directory = Path(output_directory)
        self.geometry_mask_resolution = geometry_mask_resolution
        self.geometry_mask_distance_squared = float(geometry_mask_distance_squared)

        available_regions = list(self.mesh)
        self.regions = available_regions if regions is None else list(regions)
        for region in self.regions:
            if region not in self.mesh:
                raise ValueError(f"Region {region!r} is not present in mesh_result['mesh'].")

        self.centroids: dict[str | None, np.ndarray] = {}
        self.first_axis_data: dict[str | None, np.ndarray] = {}
        self.second_axis_data: dict[str | None, np.ndarray] = {}
        self.MyMeshVisu: dict[str | None, Any] = {}

        # ``geometry_mask`` is purely a plotting mask.  True means that a point
        # on the regular plotting grid is close enough to the physical cell
        # centroids to be considered part of the 2-D geometry.  It is completely
        # separate from SensorFOAM region/field masks used for sensor placement.
        self.geometry_grid_x: dict[str | None, np.ndarray] = {}
        self.geometry_grid_y: dict[str | None, np.ndarray] = {}
        self.geometry_mask: dict[str | None, np.ndarray] = {}

        self._prepare_mesh_data()
        self._prepare_geometry_masks()
        self._setup_style()
        self._prepare_output_directories()

    def _prepare_mesh_data(self) -> None:
        """Prepare projected centroids and exact OpenFOAM mesh readers."""
        for region in self.regions:
            centroids = np.asarray(self.mesh[region]["centroids"], dtype=float)
            if centroids.ndim != 2 or centroids.shape[1] != 3:
                raise ValueError(f"Centroids for region {region!r} must have shape (N, 3).")

            self.centroids[region] = centroids
            self.first_axis_data[region] = centroids[:, self.first_axis_column]
            self.second_axis_data[region] = centroids[:, self.second_axis_column]

            fluidfoam_region = "" if region is None else str(region)
            self.MyMeshVisu[region] = ff.MeshVisu(
                path=str(self.representative_case_path),
                plane=self.orientation,
                region=fluidfoam_region,
            )

    def _prepare_geometry_masks(self) -> None:
        """Build the paper-compatible 2-D geometry mask for every region.

        This reproduces the historical visualization logic.  On a regular
        ``geometry_mask_resolution`` by ``geometry_mask_resolution`` grid, a
        point is inside the plotted geometry when it lies within the fixed
        squared-distance threshold of at least one projected cell centroid.

        This mask is only for visualization.  It is unrelated to SensorFOAM
        region masks, field masks, or sensor-placement eligibility.
        """
        for region in self.regions:
            self._build_geometry_mask(region)

    def _build_geometry_mask(self, region: str | None) -> None:
        """Construct the historical fixed-distance geometry support mask.

        The legacy notebook used::

            geometry_mask |= (X - x_i)**2 + (Y - y_i)**2 < 0.001

        for every projected cell centroid.  With one common threshold for every
        centroid, this is exactly equivalent to testing whether the distance to
        the nearest projected centroid satisfies the same threshold.  A KD-tree
        is used only to evaluate that legacy criterion efficiently; it does not
        change the mask definition.
        """
        x = np.asarray(self.first_axis_data[region], dtype=float)
        y = np.asarray(self.second_axis_data[region], dtype=float)

        if x.shape != y.shape or x.ndim != 1 or x.size < 1:
            raise ValueError(
                f"Projected centroids for region {region!r} must be aligned 1-D arrays."
            )
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError(f"Projected centroids for region {region!r} must be finite.")

        x_min = float(np.min(x))
        x_max = float(np.max(x))
        y_min = float(np.min(y))
        y_max = float(np.max(y))
        if np.isclose(x_min, x_max) or np.isclose(y_min, y_max):
            raise ValueError(
                f"Region {region!r} collapses to a line in orientation {self.orientation!r}."
            )

        grid_x, grid_y = np.meshgrid(
            np.linspace(x_min, x_max, self.geometry_mask_resolution),
            np.linspace(y_min, y_max, self.geometry_mask_resolution),
        )

        projected_points = np.column_stack((x, y))

        try:
            from scipy.spatial import cKDTree
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "scipy is required for efficient geometry-mask construction."
            ) from exc

        tree = cKDTree(projected_points)
        grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        nearest_distance, _ = tree.query(grid_points, k=1)
        nearest_distance_squared = np.asarray(nearest_distance, dtype=float) ** 2

        # Keep the strict '<' comparison from the legacy notebook exactly.
        geometry_mask = (
            nearest_distance_squared
            < self.geometry_mask_distance_squared
        ).reshape(grid_x.shape)

        self.geometry_grid_x[region] = grid_x
        self.geometry_grid_y[region] = grid_y
        self.geometry_mask[region] = geometry_mask

    def apply_geometry_mask(self, ax: plt.Axes, region: str | None) -> None:
        """Cover empty 2-D space after a contour plot.

        ``geometry_mask`` uses True for physical geometry and False for empty
        space.  The overlay deliberately fills only the False part, reproducing
        the historical notebook behavior.
        """
        if region not in self.geometry_mask:
            raise ValueError(f"Region {region!r} has no prepared geometry mask.")

        geometry_mask = self.geometry_mask[region]
        if np.all(geometry_mask):
            return

        empty_space_color = (
            "white"
            if self.theme in {"default", "off_white"}
            else "black"
        )

        ax.contourf(
            self.geometry_grid_x[region],
            self.geometry_grid_y[region],
            np.bool_(geometry_mask),
            levels=[0, 0.1],
            colors=empty_space_color,
            alpha=1,
        )

    def _prepare_output_directories(self) -> None:
        if not self.save_plots:
            return

        self.output_directory.mkdir(parents=True, exist_ok=True)
        for name in ("reconstructions", "bases", "sensors", "pod_modes"):
            (self.output_directory / name).mkdir(parents=True, exist_ok=True)

    def _setup_style(self) -> None:
        """Apply one common paper-friendly Matplotlib style."""
        style_config: dict[str, Any] = {
            "font.family": "serif",
            "font.size": self.font_size,
            "axes.labelsize": self.font_size,
            "axes.titlesize": self.font_size + 2,
            "xtick.labelsize": self.font_size - 1,
            "ytick.labelsize": self.font_size - 1,
            "legend.fontsize": self.font_size - 1,
            "lines.linewidth": 2,
            "grid.alpha": 0.3,
            "text.usetex": False,
            "mathtext.fontset": "stix",
            "font.serif": [
                "P052",
                "DejaVu Serif",
                "Times New Roman",
                "Liberation Serif",
            ],
        }

        if self.theme == "dark":
            style_config.update(
                {
                    "figure.facecolor": "#000000",
                    "axes.facecolor": "#000000",
                    "axes.edgecolor": "#ffffff",
                    "axes.labelcolor": "#ffffff",
                    "xtick.color": "#ffffff",
                    "ytick.color": "#ffffff",
                    "text.color": "#ffffff",
                    "grid.color": "#666666",
                }
            )
        elif self.theme == "off_white":
            style_config.update(
                {
                    "figure.facecolor": "#fafafa",
                    "axes.facecolor": "#ffffff",
                    "axes.edgecolor": "#333333",
                    "axes.labelcolor": "#333333",
                    "xtick.color": "#333333",
                    "ytick.color": "#333333",
                    "text.color": "#333333",
                    "grid.color": "#cccccc",
                }
            )

        plt.rcParams.update(style_config)

    @staticmethod
    def field_label(field_path: str) -> str:
        """Convert a SensorFOAM field path to a compact paper-style label."""
        field_name = field_path.rsplit("/", 1)[-1]
        if field_name == "p":
            return r"$p$"
        if field_name == "T":
            return r"$T$"
        if field_name == "U":
            return r"$|\mathbf{u}|$"
        if field_name.startswith("flux") and field_name[4:].isdigit():
            return rf"$\phi_{{{int(field_name[4:]) + 1}}}$"
        if field_name.startswith("prec") and field_name[4:].isdigit():
            return rf"$C_{{{int(field_name[4:]) + 1}}}$"
        return field_name

    def _field_info(self, field_path: str) -> dict[str, object]:
        if field_path not in self.field_layout:
            raise ValueError(f"Field {field_path!r} is not present in field_layout.")
        return self.field_layout[field_path]

    def _field_region(self, field_path: str) -> str | None:
        return self._field_info(field_path).get("region")

    def _validate_scalar_field_values(
        self,
        field_path: str,
        values: np.ndarray,
    ) -> np.ndarray:
        """Require one scalar plot value per physical mesh cell."""
        info = self._field_info(field_path)
        field_type = info.get("field_type")
        if field_type not in {"scalar", "vector_magnitude"}:
            raise ValueError(
                f"Field {field_path!r} is stored as {field_type!r}. "
                "This 2-D visualizer plots scalar fields and vector magnitudes only."
            )

        number_of_cells = int(info["number_of_cells"])
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.shape != (number_of_cells,):
            raise ValueError(
                f"Field {field_path!r} needs {number_of_cells} plot values, "
                f"got shape {values.shape}."
            )
        return values

    def add_mesh_edges(self, ax: plt.Axes, region: str | None) -> None:
        """Add exact OpenFOAM mesh edges to one Matplotlib axis.

        A fresh ``LineCollection`` must be created for every axis because one
        Matplotlib artist cannot be attached to multiple axes.
        """
        if region not in self.MyMeshVisu:
            raise ValueError(f"Region {region!r} was not prepared at initialization.")

        # Keep this code identical to the working notebook implementation.
        edges = self.MyMeshVisu[region].get_all_edgesInBox()

        line_collection = LineCollection(edges, linewidths=0.5, color='olive', alpha=0.2)
        ax.add_collection(line_collection)

        ax.autoscale_view()

    def _format_mesh_axis(self, ax: plt.Axes) -> None:
        """Apply the common formatting used for mesh/sensor plots."""
        ax.set_ylabel("")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.05)
        ax.autoscale_view()

    def _plot_geometry_background(self, ax: plt.Axes, region: str | None) -> None:
        """Draw the exact mesh geometry on one axis."""
        self.add_mesh_edges(ax, region)
        self._format_mesh_axis(ax)

    def _plot_scalar_field(
        self,
        ax: plt.Axes,
        values: np.ndarray,
        field_path: str,
        title: str,
        cmap: str = "viridis",
        levels: int = 25,
        show_mesh_edges: bool = False,
        value_limits: tuple[float, float] | None = None,
    ) -> None:
        """Plot one scalar field or vector magnitude on the projected mesh."""
        values = self._validate_scalar_field_values(field_path, values)
        region = self._field_region(field_path)
        if region not in self.first_axis_data:
            raise ValueError(
                f"Region {region!r} for field {field_path!r} was not prepared."
            )

        x = self.first_axis_data[region]
        y = self.second_axis_data[region]

        if value_limits is None:
            value_min = float(np.min(values))
            value_max = float(np.max(values))
        else:
            value_min, value_max = map(float, value_limits)

        if np.isclose(value_min, value_max):
            padding = 1.0 if value_min == 0.0 else abs(value_min) * 1e-6
            value_min -= padding
            value_max += padding

        # Pass geometry explicitly so large field values are never parsed
        # as integer triangle indices by Matplotlib.
        contour = ax.tricontourf(
            Triangulation(x, y),
            values,
            levels=levels,
            cmap=cmap,
            norm=Normalize(vmin=value_min, vmax=value_max),
        )

        # ``tricontourf`` fills the Delaunay triangulation, including triangles
        # that can span holes or concave empty regions.  Cover those unsupported
        # areas with the geometry-only mask before optionally drawing mesh edges.
        self.apply_geometry_mask(ax, region)

        if show_mesh_edges:
            self.add_mesh_edges(ax, region)

        colorbar = plt.colorbar(
            contour,
            ax=ax,
            location="top",
            shrink=0.82,
            pad=0.08,
        )
        formatter = ticker.ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((0, 0))
        colorbar.ax.xaxis.set_major_formatter(formatter)
        colorbar.locator = MaxNLocator(nbins=4)
        colorbar.ax.tick_params(labelsize=max(self.font_size - 2, 1))
        colorbar.update_ticks()

        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(title, fontsize=self.font_size + 1)

    def plot_geometry_mask(
        self,
        region: str | None,
        save: bool | None = None,
        show: bool | None = None,
    ) -> None:
        """Display the generated geometry mask for quick visual verification."""
        if region not in self.geometry_mask:
            raise ValueError(f"Region {region!r} has no prepared geometry mask.")

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.contourf(
            self.geometry_grid_x[region],
            self.geometry_grid_y[region],
            self.geometry_mask[region].astype(float),
            levels=[-0.1, 0.5, 1.1],
            cmap="binary",
        )
        self.add_mesh_edges(ax, region)
        self._format_mesh_axis(ax)
        ax.set_xlabel(f"Geometry mask: {region}")

        region_name = "default" if region is None else str(region)
        save_path = self.output_directory / f"geometry_mask_{region_name}"
        self._finish_figure(fig, save_path, show=show, save=save)

    def _finish_figure(
        self,
        fig: plt.Figure,
        save_path: Path | None,
        show: bool | None,
        save: bool | None,
    ) -> None:
        """Save/show a figure using class defaults unless explicitly overridden."""
        should_show = self.show_plots if show is None else show
        should_save = self.save_plots if save is None else save

        if not isinstance(should_show, bool) or not isinstance(should_save, bool):
            raise ValueError("show and save must be Boolean values when supplied.")

        if should_save:
            if save_path is None:
                raise ValueError("A save path is required when save=True.")
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
            fig.savefig(save_path.with_suffix(".png"), dpi=300, bbox_inches="tight")

        if should_show:
            plt.show()
        else:
            plt.close(fig)
