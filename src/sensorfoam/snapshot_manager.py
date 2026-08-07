"""Discover OpenFOAM snapshots without changing the source data.

This file contains :class:`SnapshotManager`, the first step in SensorFOAM's
small workflow.  An OpenFOAM *snapshot* is one case at one numeric time, such
as ``case_001/0.5``.  The manager finds those directories and returns ordinary
dictionaries that the matrix builder can later read.

The manager assumes a source directory whose immediate child directories are
OpenFOAM cases.  A case usually contains ``constant``, ``system``, and numeric
time directories.  Fields may be directly inside a time directory (the default
region) or inside direct child region directories.  It only reads directory
names; it never creates, copies, links, renames, or writes any source files.

Example:
    manager = SnapshotManager("/data/openfoam_cases")
    training, testing = manager.create_split(random_seed=42)
    print(manager.available_fields)
"""

from __future__ import annotations

import math
import random
from pathlib import Path


class SnapshotManager:
    """Inspect OpenFOAM cases and select ordered training/testing snapshots.

    This class is responsible only for profiling the original directory tree
    and choosing snapshots.  It does not read field values, build matrices, or
    modify OpenFOAM cases.

    Args:
        source_directory: Directory whose immediate child directories are cases.
        include_zero: Include a numeric time equal to zero when true.

    Important attributes:
        source_directory: The source path as a :class:`pathlib.Path`.
        case_names: Case names sorted alphabetically.
        times_by_case: Mapping from a case name to numerically sorted time names.
        snapshots: Ordered list of dictionaries.  Every dictionary contains
            ``case_name``, ``case_path``, ``time_name``, ``time_path``, and
            ``snapshot_id`` (for example, ``case_001/0.5``).
        available_fields: Field paths from the first snapshot, such as ``p`` or
            ``fluid/U``.
        regions: Regions from the first snapshot. ``None`` means default region.

    Normal use:
        1. Construct the manager to profile a directory.
        2. Inspect ``snapshots`` or ``available_fields`` if useful.
        3. Call :meth:`create_split` to get two lists of snapshot dictionaries.

    Example:
        manager = SnapshotManager("/data/cases")
        training, testing = manager.create_split(
            case_fraction=0.8, time_fraction_per_case=0.7, random_seed=42
        )
    """

    def __init__(self, source_directory: str | Path, include_zero: bool = False) -> None:
        """Profile one source directory during construction.

        Profiling belongs here because it is this class's single job.  The
        operation reads only directory entries, so it is much cheaper than
        reading numerical OpenFOAM fields.

        Args:
            source_directory: Path containing candidate case directories.
            include_zero: Whether a numeric time value of zero is a snapshot.

        Raises:
            FileNotFoundError: If the source directory does not exist.
            NotADirectoryError: If the source path is not a directory.
            ValueError: If no cases or eligible snapshots are found.
        """
        # Convert once so every later path operation uses pathlib.Path.
        self.source_directory = Path(source_directory).expanduser()
        self.include_zero = include_zero

        # Fail early because later discovery assumes this path can be listed.
        if not self.source_directory.exists():
            raise FileNotFoundError(f"Source directory does not exist: {self.source_directory}")
        if not self.source_directory.is_dir():
            raise NotADirectoryError(f"Source path is not a directory: {self.source_directory}")

        # These plain lists and dictionaries are the complete manager state.
        self.case_names: list[str] = []
        self.times_by_case: dict[str, list[str]] = {}
        self.snapshots: list[dict[str, object]] = []
        self.available_fields: list[str] = []
        self.regions: list[str | None] = []

        # Find cases, then their time directories, then fields in first snapshot.
        self._discover_cases_and_snapshots()
        self._discover_fields_in_first_snapshot()
        # Compare field names in every snapshot before matrix construction can begin.
        self._validate_field_consistency()

    def create_split(
        self,
        *,
        training_snapshot_ids: list[str] | None = None,
        case_fraction: float = 1.0,
        time_fraction_per_case: float = 1.0,
        random_seed: int | None = None,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Return ordered training and testing snapshot lists.

        A random split chooses cases first and time directories second.  Ceiling
        counts make sure a positive fraction selects at least one case and one
        time per selected case.  The final lists follow ``self.snapshots`` order,
        rather than the random sampling order, for reproducible matrix columns.

        Args:
            training_snapshot_ids: Optional explicit IDs such as ``case_001/0.1``.
                When given, all other catalog snapshots are testing snapshots.
            case_fraction: Fraction of cases selected for training, in ``(0, 1]``.
            time_fraction_per_case: Fraction of a selected case's times to use.
            random_seed: Seed for a local random generator; global random state
                is never changed.

        Returns:
            A pair ``(training, testing)`` of snapshot-dictionary lists.

        Raises:
            ValueError: If fractions, explicit IDs, or duplicate IDs are invalid.
        """
        if training_snapshot_ids is not None:
            # [] is an explicit request with no training data, unlike None, which
            # means use the normal random-selection path.
            if not training_snapshot_ids:
                raise ValueError("training_snapshot_ids must contain at least one snapshot ID.")
            # A set detects accidental repeated IDs before selecting anything.
            if len(set(training_snapshot_ids)) != len(training_snapshot_ids):
                raise ValueError("training_snapshot_ids contains duplicates.")

            known_ids = {snapshot["snapshot_id"] for snapshot in self.snapshots}
            unknown_ids = [item for item in training_snapshot_ids if item not in known_ids]
            if unknown_ids:
                raise ValueError(f"Unknown training snapshot IDs: {unknown_ids}")
            selected_ids = set(training_snapshot_ids)
        else:
            self._validate_fraction(case_fraction, "case_fraction")
            self._validate_fraction(time_fraction_per_case, "time_fraction_per_case")

            # A local generator makes a seed reproducible without affecting users.
            random_generator = random.Random(random_seed)
            number_of_cases = math.ceil(len(self.case_names) * case_fraction)
            selected_cases = set(random_generator.sample(self.case_names, number_of_cases))
            selected_ids: set[str] = set()

            # Choose eligible times independently within each chosen case.
            for case_name in self.case_names:
                if case_name not in selected_cases:
                    continue
                time_names = self.times_by_case[case_name]
                number_of_times = math.ceil(len(time_names) * time_fraction_per_case)
                selected_times = set(random_generator.sample(time_names, number_of_times))
                selected_ids.update(f"{case_name}/{time_name}" for time_name in selected_times)

        # Preserve the manager's deterministic order in both outputs.
        training = [snapshot for snapshot in self.snapshots if snapshot["snapshot_id"] in selected_ids]
        testing = [snapshot for snapshot in self.snapshots if snapshot["snapshot_id"] not in selected_ids]
        return training, testing

    def _discover_cases_and_snapshots(self) -> None:
        """Fill case, time, and snapshot lists from the source directory.

        Numeric sorting is important: alphabetical sorting puts ``"10"`` before
        ``"2"``, while OpenFOAM time directories represent numerical values.
        Only immediate children are considered cases, which keeps discovery
        simple and avoids accidentally treating nested region directories as
        separate cases.

        Raises:
            ValueError: If no OpenFOAM-like cases or eligible times are found.
        """
        # Alphabetical case ordering works for ordinary names such as case_001.
        for case_path in sorted(self.source_directory.iterdir(), key=lambda path: path.name):
            if not case_path.is_dir() or case_path.name.startswith("."):
                continue
            if not self._looks_like_case(case_path):
                continue

            time_names = self._discover_times(case_path)
            # A case may contain constant and system but still have no usable
            # snapshots. It must not participate in random case selection.
            if not time_names:
                continue
            self.case_names.append(case_path.name)
            self.times_by_case[case_path.name] = time_names

            # Each dictionary contains all paths needed to read this snapshot later.
            for time_name in time_names:
                time_path = case_path / time_name
                self.snapshots.append(
                    {
                        "case_name": case_path.name,
                        "case_path": case_path,
                        "time_name": time_name,
                        "time_path": time_path,
                        "snapshot_id": f"{case_path.name}/{time_name}",
                    }
                )

        if not self.case_names:
            # Eligible cases and snapshots are added together, so an empty case
            # list means no usable numeric times survived the selection policy.
            hint = " Use include_zero=True to include time 0." if not self.include_zero else ""
            raise ValueError(f"No eligible numeric time directories found.{hint}")

    def _looks_like_case(self, case_path: Path) -> bool:
        """Return whether a directory has a simple OpenFOAM case indicator.

        ``constant`` and ``system`` are common OpenFOAM directories.  A numeric
        time directory is also enough to recognize a case, even if time zero is
        excluded from this manager's snapshot list.

        Args:
            case_path: Immediate child directory being considered as a case.

        Returns:
            True when at least one OpenFOAM indicator is present.
        """
        if (case_path / "constant").is_dir() or (case_path / "system").is_dir():
            return True
        return any(path.is_dir() and self._time_value(path.name) is not None for path in case_path.iterdir())

    def _discover_times(self, case_path: Path) -> list[str]:
        """Return eligible numeric time names from one case in numeric order.

        Args:
            case_path: OpenFOAM case directory to inspect.

        Returns:
            Time-directory names sorted by their numeric float value.
        """
        numeric_times: list[tuple[float, str]] = []
        for path in case_path.iterdir():
            if not path.is_dir() or path.name.startswith("."):
                continue
            time_value = self._time_value(path.name)
            if time_value is None or (time_value == 0 and not self.include_zero):
                continue
            numeric_times.append((time_value, path.name))
        return [time_name for _, time_name in sorted(numeric_times)]

    @staticmethod
    def _time_value(name: str) -> float | None:
        """Convert one directory name to a finite float, or return ``None``.

        ``nan`` and positive or negative infinity are not physical snapshot
        times, so they are rejected even though Python can convert their names.

        Args:
            name: Candidate directory name.

        Returns:
            A finite float, or ``None`` for a nonnumeric/invalid name.
        """
        try:
            value = float(name)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    def _discover_named_regions(self, case_path: Path) -> list[str]:
        """Return named regions defined by constant/<region>/polyMesh.

        A time directory can contain helper directories such as uniform that are
        not mesh regions. The constant-directory mesh structure is the reliable
        OpenFOAM definition used here.

        Args:
            case_path: Original case directory containing constant.

        Returns:
            Alphabetically ordered names of real named mesh regions.
        """
        constant_path = case_path / "constant"
        if not constant_path.is_dir():
            return []
        return [
            child.name
            for child in sorted(constant_path.iterdir(), key=lambda path: path.name)
            if child.is_dir()
            and not child.name.startswith(".")
            and (child / "polyMesh").is_dir()
        ]

    def _list_fields_in_snapshot(self, snapshot: dict[str, object]) -> list[str]:
        """Return normalized default and named-region field paths from one snapshot.

        Default-region files are returned as p or U. Named-region files are
        returned as fluid/p or fluid/U. Directories in a time folder are ignored
        unless the case mesh explicitly defines them as regions.

        Args:
            snapshot: Dictionary containing time_path and case_path.

        Returns:
            Deterministically ordered field paths without numerical field reads.
        """
        time_path = snapshot["time_path"]
        case_path = snapshot["case_path"]
        assert isinstance(time_path, Path)
        assert isinstance(case_path, Path)

        default_fields = [
            path.name
            for path in sorted(time_path.iterdir(), key=lambda path: path.name)
            if path.is_file() and not path.name.startswith(".")
        ]
        named_fields: list[str] = []
        for region_name in self._discover_named_regions(case_path):
            region_time_path = time_path / region_name
            if not region_time_path.is_dir():
                continue
            named_fields.extend(
                f"{region_name}/{path.name}"
                for path in sorted(region_time_path.iterdir(), key=lambda path: path.name)
                if path.is_file() and not path.name.startswith(".")
            )
        return default_fields + named_fields

    def _discover_fields_in_first_snapshot(self) -> None:
        """List fields and real mesh regions from the first ordered snapshot.

        This records only filenames. None represents the default region when it
        has direct field files; named regions need both a polyMesh and fields.
        """
        first_snapshot = self.snapshots[0]
        self.available_fields = self._list_fields_in_snapshot(first_snapshot)
        self.regions = []

        # Default field paths have no slash, while named-region paths do.
        if any("/" not in field_path for field_path in self.available_fields):
            self.regions.append(None)
        case_path = first_snapshot["case_path"]
        assert isinstance(case_path, Path)
        for region_name in self._discover_named_regions(case_path):
            if any(field_path.startswith(f"{region_name}/") for field_path in self.available_fields):
                self.regions.append(region_name)

    def _validate_field_consistency(self) -> None:
        """Verify that every snapshot exposes the same normalized field-path set.

        Names are compared without reading numerical values, so missing variables
        are found before matrix allocation.

        Raises:
            ValueError: If a snapshot has missing or unexpected field paths.
        """
        reference_snapshot = self.snapshots[0]
        reference_fields = set(self.available_fields)
        for snapshot in self.snapshots[1:]:
            current_fields = set(self._list_fields_in_snapshot(snapshot))
            if current_fields == reference_fields:
                continue
            missing_fields = sorted(reference_fields - current_fields)
            unexpected_fields = sorted(current_fields - reference_fields)
            raise ValueError(
                f"Field inconsistency found in snapshot '{snapshot['snapshot_id']}'. "
                f"Reference snapshot: '{reference_snapshot['snapshot_id']}'. "
                f"Missing fields: {missing_fields}. Unexpected fields: {unexpected_fields}."
            )

    @staticmethod
    def _validate_fraction(value: float, name: str) -> None:
        """Check one selection fraction before random sampling.

        Args:
            value: Candidate fraction.
            name: Name used to make a useful error message.

        Raises:
            ValueError: If the value is outside the interval ``(0, 1]``.
        """
        if not 0 < value <= 1:
            raise ValueError(f"{name} must be greater than 0 and no greater than 1.")
