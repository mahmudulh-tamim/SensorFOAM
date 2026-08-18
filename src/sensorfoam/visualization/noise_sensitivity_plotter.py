"""Plot paper-style GEIM noise-sensitivity results.

This module contains plotting/statistical post-processing only.  The numerical
experiment belongs in ``noise_sensitivity.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..analysis.noise_sensitivity import NoiseSensitivityResult


class NoiseSensitivityPlotter:
    """Create the paper-style log noise-sensitivity figure.

    The plotter intentionally receives a completed
    :class:`NoiseSensitivityResult`.  It does not reconstruct snapshots and it
    does not know anything about OpenFOAM meshes.

    Annotation positions are specified in axes-relative coordinates. The
    defaults place the empirical and theoretical text in the upper-left corner
    of each subplot.
    """

    TRUE_ERROR_LABEL = (
        r"$\sqrt{\mathbb{E}\left[\left\|\psi_j-"
        r"\mathcal{J}_j^{\,N_\varepsilon}(\mathbf{y})"
        r"\right\|^2_{\mathcal{V}_j(\Omega)}\right]}$"
    )

    RECONSTRUCTION_ERROR_LABEL = (
        r"$\sqrt{\mathbb{E}\left[\left\|"
        r"\mathcal{I}^{\,N_\varepsilon}_j(\boldsymbol{\Psi})-"
        r"\mathcal{J}_j^{N_\varepsilon}(\mathbf{y})"
        r"\right\|^2_{\mathcal{V}_j(\Omega)}\right]}$"
    )

    def __init__(
        self,
        result: NoiseSensitivityResult,
        *,
        save_plots: bool = True,
        show_plots: bool = False,
        font_size: int = 18,
        output_directory: str | Path = "plots",
        empirical_text_position: tuple[float, float] = (0.03, 0.95),
        theoretical_text_position: tuple[float, float] = (0.03, 0.87),
    ) -> None:
        self.result = result
        self.save_plots = bool(save_plots)
        self.show_plots = bool(show_plots)
        self.font_size = int(font_size)
        self.output_directory = Path(output_directory)

        self.empirical_text_position = self._validate_text_position(
            empirical_text_position,
            name="empirical_text_position",
        )
        self.theoretical_text_position = self._validate_text_position(
            theoretical_text_position,
            name="theoretical_text_position",
        )

    def plot_snapshot(
        self,
        *,
        rank: int,
        snapshot: int | str,
        fields: Sequence[str],
        normalized: bool = False,
        statistic: str = "rms",
        include_global: bool = True,
        n_columns: int = 3,
        confidence_multiplier: float = 3.0,
        save: bool | None = None,
        show: bool | None = None,
        filename: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Plot log10(error) against log10(sensor-noise standard deviation).

        Returns:
            A dictionary containing the fitted slope, fitted intercept,
            parameter standard errors, and theoretical intercept for every
            plotted field (plus ``"global"`` when requested).

        Notes:
            ``normalized=True`` reproduces the legacy field-wise normalization
            by the norm of the true field in the selected snapshot.

            The legacy notebook did not define a normalized global theoretical
            trace.  This method therefore rejects
            ``normalized=True, include_global=True`` rather than silently
            inventing one.
        """
        if not fields:
            raise ValueError("fields must not be empty.")
        if n_columns < 1:
            raise ValueError("n_columns must be >= 1.")
        if confidence_multiplier <= 0:
            raise ValueError(
                "confidence_multiplier must be positive."
            )

        statistic_key = statistic.strip().lower()
        if statistic_key not in {"rms", "mean"}:
            raise ValueError(
                "statistic must be 'rms' or 'mean'."
            )

        if normalized and include_global:
            raise NotImplementedError(
                "Global normalized theoretical trace is not defined by "
                "the legacy paper workflow. Plot normalized field errors "
                "without include_global=True."
            )

        # Validate early before constructing a figure.
        self.result.rank_index(rank)
        snapshot_index = self.result.snapshot_index(snapshot)
        for field_path in fields:
            self.result.field_index(field_path)

        import matplotlib.pyplot as plt

        style_config = {
            "font.family": "serif",
            "font.size": self.font_size,
            "axes.labelsize": self.font_size + 2,
            "axes.titlesize": self.font_size + 2,
            "xtick.labelsize": self.font_size,
            "ytick.labelsize": self.font_size,
            "legend.fontsize": self.font_size,
            "grid.alpha": 0.3,
            "text.usetex": False,
            "mathtext.fontset": "stix",
        }

        n_panels = len(fields) + int(include_global)
        n_rows = int(np.ceil(n_panels / n_columns))

        x_values = np.log10(
            self.result.noise_standard_deviations
        )
        common_ratio = (
            self.result.common_mean_to_sigma_ratio()
        )

        fit_results: dict[str, dict[str, float]] = {}

        with plt.rc_context(style_config):
            fig, axes = plt.subplots(
                n_rows,
                n_columns,
                figsize=(6 * n_columns, 5.5 * n_rows),
                squeeze=False,
            )
            axes_flat = axes.ravel()

            for panel_index, field_path in enumerate(fields):
                ax = axes_flat[panel_index]

                true_samples = self.result.field_samples(
                    comparison="true",
                    rank=rank,
                    snapshot=snapshot,
                    field_path=field_path,
                    normalized=normalized,
                )
                reconstruction_samples = (
                    self.result.field_samples(
                        comparison="reconstruction",
                        rank=rank,
                        snapshot=snapshot,
                        field_path=field_path,
                        normalized=normalized,
                    )
                )

                true_value, true_error = self._calculate_stats(
                    true_samples,
                    statistic=statistic_key,
                )
                reconstruction_value, reconstruction_error = (
                    self._calculate_stats(
                        reconstruction_samples,
                        statistic=statistic_key,
                    )
                )

                log_true, log_true_error = (
                    self._to_log10_with_uncertainty(
                        true_value,
                        true_error,
                    )
                )
                log_reconstruction, log_reconstruction_error = (
                    self._to_log10_with_uncertainty(
                        reconstruction_value,
                        reconstruction_error,
                    )
                )

                fit = self._fit_weighted_line(
                    x_values,
                    log_reconstruction,
                    log_reconstruction_error,
                )

                theoretical_values = (
                    self._field_theoretical_values(
                        rank=rank,
                        snapshot_index=snapshot_index,
                        field_path=field_path,
                        normalized=normalized,
                    )
                )
                log_theoretical = np.log10(
                    theoretical_values
                )

                theoretical_intercept = (
                    self._theoretical_intercept_if_scaled_family(
                        x_values=x_values,
                        log_theoretical=log_theoretical,
                        common_ratio=common_ratio,
                    )
                )

                fit["theoretical_intercept"] = (
                    theoretical_intercept
                )
                fit["common_mean_to_sigma_ratio"] = (
                    np.nan
                    if common_ratio is None
                    else common_ratio
                )
                fit_results[field_path] = fit

                self._plot_one_panel(
                    ax=ax,
                    x_values=x_values,
                    log_true=log_true,
                    log_true_error=log_true_error,
                    log_reconstruction=log_reconstruction,
                    log_reconstruction_error=(
                        log_reconstruction_error
                    ),
                    fit=fit,
                    log_theoretical=log_theoretical,
                    theoretical_intercept=(
                        theoretical_intercept
                    ),
                    title=self._field_label(field_path),
                    confidence_multiplier=(
                        confidence_multiplier
                    ),
                    statistic=statistic_key,
                )

            if include_global:
                panel_index = len(fields)
                ax = axes_flat[panel_index]

                true_samples = self.result.global_samples(
                    comparison="true",
                    rank=rank,
                    snapshot=snapshot,
                )
                reconstruction_samples = (
                    self.result.global_samples(
                        comparison="reconstruction",
                        rank=rank,
                        snapshot=snapshot,
                    )
                )

                true_value, true_error = self._calculate_stats(
                    true_samples,
                    statistic=statistic_key,
                )
                reconstruction_value, reconstruction_error = (
                    self._calculate_stats(
                        reconstruction_samples,
                        statistic=statistic_key,
                    )
                )

                log_true, log_true_error = (
                    self._to_log10_with_uncertainty(
                        true_value,
                        true_error,
                    )
                )
                log_reconstruction, log_reconstruction_error = (
                    self._to_log10_with_uncertainty(
                        reconstruction_value,
                        reconstruction_error,
                    )
                )

                fit = self._fit_weighted_line(
                    x_values,
                    log_reconstruction,
                    log_reconstruction_error,
                )

                rank_index = self.result.rank_index(rank)
                theoretical_values = (
                    self.result.global_theoretical_reconstruction_rms[
                        rank_index,
                        :
                    ].copy()
                )
                log_theoretical = np.log10(
                    theoretical_values
                )

                theoretical_intercept = (
                    self._theoretical_intercept_if_scaled_family(
                        x_values=x_values,
                        log_theoretical=log_theoretical,
                        common_ratio=common_ratio,
                    )
                )

                fit["theoretical_intercept"] = (
                    theoretical_intercept
                )
                fit["common_mean_to_sigma_ratio"] = (
                    np.nan
                    if common_ratio is None
                    else common_ratio
                )
                fit_results["global"] = fit

                self._plot_one_panel(
                    ax=ax,
                    x_values=x_values,
                    log_true=log_true,
                    log_true_error=log_true_error,
                    log_reconstruction=log_reconstruction,
                    log_reconstruction_error=(
                        log_reconstruction_error
                    ),
                    fit=fit,
                    log_theoretical=log_theoretical,
                    theoretical_intercept=(
                        theoretical_intercept
                    ),
                    title=r"$\mathrm{Global}$",
                    confidence_multiplier=(
                        confidence_multiplier
                    ),
                    statistic=statistic_key,
                )

            for unused_index in range(
                n_panels,
                axes_flat.size,
            ):
                axes_flat[unused_index].axis("off")

            # Show x tick labels only on the bottom occupied row and y labels
            # only in the first column, matching the compact paper layout.
            for panel_index in range(n_panels):
                row, column = divmod(
                    panel_index,
                    n_columns,
                )
                ax = axes_flat[panel_index]

                if row == n_rows - 1:
                    ax.set_xlabel(r"$\log_{10}(\sigma)$")
                else:
                    ax.tick_params(
                        axis="x",
                        labelbottom=False,
                    )

                if column == 0:
                    y_name = (
                        "RMSE"
                        if statistic_key == "rms"
                        else "Mean Error"
                    )
                    ax.set_ylabel(
                        rf"$\log_{{10}}(\mathrm{{{y_name}}})$"
                    )

            handles, labels = (
                axes_flat[0].get_legend_handles_labels()
            )
            by_label = dict(zip(labels, handles))

            fig.legend(
                list(by_label.values()),
                list(by_label.keys()),
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=2,
                frameon=True,
            )

            # Reserve explicit space for the figure-level legend instead of
            # allowing it to overlap a panel.
            fig.tight_layout(
                rect=(0.0, 0.0, 1.0, 0.91)
            )

            should_save = (
                self.save_plots
                if save is None
                else bool(save)
            )
            should_show = (
                self.show_plots
                if show is None
                else bool(show)
            )

            if should_save:
                self.output_directory.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                if filename is None:
                    snapshot_name = self.result.snapshot_ids[
                        snapshot_index
                    ].replace("/", "_")
                    filename = (
                        f"Log_Sensitivity_"
                        f"Rank_{rank}_"
                        f"Snapshot_{snapshot_name}"
                    )

                fig.savefig(
                    self.output_directory
                    / f"{filename}.png",
                    dpi=600,
                    bbox_inches="tight",
                )
                fig.savefig(
                    self.output_directory
                    / f"{filename}.pdf",
                    dpi=300,
                    bbox_inches="tight",
                )

            if should_show:
                plt.show()
            else:
                plt.close(fig)

        return fit_results

    def _plot_one_panel(
        self,
        *,
        ax: Any,
        x_values: np.ndarray,
        log_true: np.ndarray,
        log_true_error: np.ndarray,
        log_reconstruction: np.ndarray,
        log_reconstruction_error: np.ndarray,
        fit: dict[str, float],
        log_theoretical: np.ndarray,
        theoretical_intercept: float,
        title: str,
        confidence_multiplier: float,
        statistic: str,
    ) -> None:
        """Draw one field/global panel."""
        ax.errorbar(
            x_values,
            log_true,
            yerr=log_true_error,
            fmt="<",
            color="darkorange",
            alpha=0.7,
            markersize=9,
            capsize=3,
            label=self.TRUE_ERROR_LABEL,
        )

        ax.errorbar(
            x_values,
            log_reconstruction,
            yerr=log_reconstruction_error,
            fmt=">",
            color="navy",
            alpha=0.7,
            markersize=9,
            capsize=3,
            label=self.RECONSTRUCTION_ERROR_LABEL,
        )

        if np.isfinite(fit["slope"]):
            x_stop = max(0.0, float(np.max(x_values)))
            x_fit = np.linspace(
                float(np.min(x_values)),
                x_stop,
                100,
            )
            y_fit = (
                fit["slope"] * x_fit
                + fit["intercept"]
            )
            ax.plot(
                x_fit,
                y_fit,
                "--",
                color="navy",
                alpha=0.8,
                linewidth=1.5,
            )

        ax.axvline(
            x=0.0,
            color="crimson",
            linestyle="dashdot",
            linewidth=2,
            alpha=0.6,
        )
        ax.plot(
            x_values,
            log_theoretical,
            ":",
            color="teal",
            linewidth=2,
            alpha=0.9,
            label="Theoretical noise RMS",
        )

        # A single theoretical intercept exists only when every Gaussian case
        # has the same mean/sigma ratio. Then all cases are scaled versions of
        # one base distribution and log10(RMS) has theoretical slope one.
        if np.isfinite(theoretical_intercept):
            ax.axhline(
                y=theoretical_intercept,
                color="teal",
                linestyle="dotted",
                linewidth=1.2,
                alpha=0.45,
            )

        if np.isfinite(fit["intercept"]):
            empirical_text = (
                "Empirical: "
                f"{fit['intercept']:.3f} "
                r"$\pm$ "
                f"{confidence_multiplier * fit['intercept_error']:.3f}"
            )
        else:
            empirical_text = "Empirical fit unavailable"

        if np.isfinite(theoretical_intercept):
            theoretical_text = (
                "Theoretical intercept: "
                f"{theoretical_intercept:.3f}"
            )
        else:
            theoretical_text = (
                "Theoretical RMS: case-dependent"
            )

        # Axes-relative coordinates are robust to figure size, unlike the
        # legacy hard-coded -350 point offset.
        ax.text(
            self.empirical_text_position[0],
            self.empirical_text_position[1],
            empirical_text,
            transform=ax.transAxes,
            color="navy",
            fontweight="bold",
            fontsize=self.font_size - 2,
            ha="left",
            va="top",
            bbox={
                "facecolor": "white",
                "alpha": 0.8,
                "edgecolor": "none",
                "pad": 1,
            },
        )
        ax.text(
            self.theoretical_text_position[0],
            self.theoretical_text_position[1],
            theoretical_text,
            transform=ax.transAxes,
            color="teal",
            fontweight="bold",
            fontsize=self.font_size - 2,
            ha="left",
            va="top",
            bbox={
                "facecolor": "white",
                "alpha": 0.7,
                "edgecolor": "none",
                "pad": 1,
            },
        )

        ax.set_title(
            title,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)

    def _field_theoretical_values(
        self,
        *,
        rank: int,
        snapshot_index: int,
        field_path: str,
        normalized: bool,
    ) -> np.ndarray:
        """Return theoretical reconstruction RMS for every noise case."""
        rank_index = self.result.rank_index(rank)
        field_index = self.result.field_index(field_path)

        values = (
            self.result.theoretical_reconstruction_rms_by_field[
                rank_index,
                :,
                field_index,
            ].copy()
        )

        if normalized:
            reference_norm = (
                self.result.field_reference_norms[
                    snapshot_index,
                    field_index,
                ]
            )
            if reference_norm <= 0:
                raise ZeroDivisionError(
                    f"Cannot normalize theoretical value for "
                    f"{field_path!r}: reference norm is "
                    f"{reference_norm}."
                )
            values /= reference_norm

        if np.any(values <= 0):
            raise ValueError(
                f"Theoretical values for {field_path!r} must be "
                "positive for log10 plotting."
            )

        return values

    @staticmethod
    def _theoretical_intercept_if_scaled_family(
        *,
        x_values: np.ndarray,
        log_theoretical: np.ndarray,
        common_ratio: float | None,
    ) -> float:
        """Return the log-log intercept when the noise family scales with sigma.

        If ``mean / sigma`` is constant across cases, the entire Gaussian
        distribution scales with sigma.  Then the theoretical log-RMS relation
        has slope one, and ``log_RMS - log_sigma`` is a constant intercept.
        """
        if common_ratio is None:
            return float("nan")

        intercept_values = (
            log_theoretical - x_values
        )
        return float(np.mean(intercept_values))

    @staticmethod
    def _calculate_stats(
        data: np.ndarray,
        *,
        statistic: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return value and standard error for each noise level.

        The RMS uncertainty uses the same delta-method approximation as the
        legacy paper notebook.
        """
        if data.ndim != 2:
            raise ValueError(
                "data must have shape "
                "(noise_levels, realizations)."
            )
        if data.shape[1] < 2:
            raise ValueError(
                "At least two realizations are needed."
            )

        mean_value = np.mean(data, axis=1)
        standard_deviation = np.std(
            data,
            axis=1,
            ddof=1,
        )
        n_samples = data.shape[1]

        if statistic == "mean":
            value = mean_value
            standard_error = (
                standard_deviation
                / np.sqrt(n_samples)
            )
            return value, standard_error

        value = np.sqrt(
            np.mean(data**2, axis=1)
        )

        numerator = (
            standard_deviation
            * np.sqrt(
                2 * mean_value**2
                + standard_deviation**2
            )
        )
        denominator = np.sqrt(
            (
                mean_value**2
                + standard_deviation**2
            )
            * n_samples
            * 2
        )

        standard_error = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        )

        return value, standard_error

    @staticmethod
    def _to_log10_with_uncertainty(
        value: np.ndarray,
        standard_error: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagate linear uncertainty through ``log10``."""
        if np.any(value <= 0):
            raise ValueError(
                "All plotted error values must be positive for "
                "log10 transformation."
            )

        log_value = np.log10(value)
        log_error = (
            standard_error
            / (value * np.log(10.0))
        )

        return log_value, log_error

    @staticmethod
    def _fit_weighted_line(
        x_values: np.ndarray,
        y_values: np.ndarray,
        y_errors: np.ndarray,
    ) -> dict[str, float]:
        """Fit ``y = slope*x + intercept`` with absolute uncertainties."""
        try:
            from scipy.optimize import curve_fit
        except ImportError as exc:
            raise RuntimeError(
                "scipy is required for weighted sensitivity fitting."
            ) from exc

        valid = (
            np.isfinite(x_values)
            & np.isfinite(y_values)
            & np.isfinite(y_errors)
            & (y_errors > 0)
        )

        if np.count_nonzero(valid) < 2:
            return {
                "slope": np.nan,
                "intercept": np.nan,
                "slope_error": np.nan,
                "intercept_error": np.nan,
            }

        def linear_model(
            x: np.ndarray,
            slope: float,
            intercept: float,
        ) -> np.ndarray:
            return slope * x + intercept

        parameters, covariance = curve_fit(
            linear_model,
            x_values[valid],
            y_values[valid],
            sigma=y_errors[valid],
            absolute_sigma=True,
        )

        parameter_errors = np.sqrt(
            np.diag(covariance)
        )

        return {
            "slope": float(parameters[0]),
            "intercept": float(parameters[1]),
            "slope_error": float(parameter_errors[0]),
            "intercept_error": float(
                parameter_errors[1]
            ),
        }

    @staticmethod
    def _validate_text_position(
        position: tuple[float, float],
        *,
        name: str,
    ) -> tuple[float, float]:
        """Validate an axes-relative text position.

        Positions use Matplotlib axes coordinates:
            x = 0 is the left edge, x = 1 is the right edge.
            y = 0 is the bottom edge, y = 1 is the top edge.
        """
        if len(position) != 2:
            raise ValueError(
                f"{name} must contain exactly two values: (x, y)."
            )

        x = float(position[0])
        y = float(position[1])

        if not np.isfinite(x) or not np.isfinite(y):
            raise ValueError(
                f"{name} values must be finite."
            )

        return x, y

    @staticmethod
    def _field_label(field_path: str) -> str:
        """Return concise mathtext labels for common paper fields."""
        field_name = field_path.split("/")[-1]

        if field_name == "p":
            return r"$p$"
        if field_name == "T":
            return r"$T$"
        if field_name == "U":
            return r"$\|\mathbf{u}\|$"

        if field_name.startswith("flux"):
            try:
                number = int(field_name[4:]) + 1
                return rf"$\phi_{{{number}}}$"
            except ValueError:
                pass

        if field_name.startswith("prec"):
            try:
                number = int(field_name[4:]) + 1
                return rf"$C_{{{number}}}$"
            except ValueError:
                pass

        return field_name
