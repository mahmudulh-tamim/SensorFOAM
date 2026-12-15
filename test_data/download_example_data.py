"""Fetch and verify the MSFR data for the SensorFOAM paper notebook."""

import argparse
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


URL = "https://zenodo.org/records/21896632/files/case_space.tar.xz?download=1"
SHA256 = "2e8b6f39cf7b4a8c9d021b7fa70c177d2a62e661f37187a8860eb665640fa266"
DEFAULT_DESTINATION = Path(__file__).resolve().parent / "msfr"


def prepare(destination: Path, archive: Path | None = None) -> Path:
    """Install the two archive directories together, leaving existing data alone."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"{destination} already exists. Use the existing data or choose another --destination."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".msfr-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "data"
        staged.mkdir()
        if archive is None:
            archive = Path(tmp) / "case_space.tar.xz"
            print(f"Downloading {URL} (315 MB)", flush=True)
            with urlopen(URL, timeout=120) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)

        digest = hashlib.sha256()
        with archive.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != SHA256:
                raise ValueError(
                    "SHA-256 mismatch. Use the full case_space.tar.xz from Zenodo 21896632."
                )
            print("Verified SHA-256. Extracting the ten cases and license notices.", flush=True)
            source.seek(0)
            with tarfile.open(fileobj=source, mode="r:xz") as data:
                for member in data:
                    path = Path(member.name)
                    if (not path.parts or path.parts[0] not in {"case_space", "LICENSES"}
                            or ".." in path.parts or not (member.isdir() or member.isfile())):
                        raise ValueError(f"Unexpected archive entry {member.name!r}")
                    # Write only ordinary files. Do not restore ownership or permissions.
                    if member.isfile():
                        target = staged / path
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with data.extractfile(member) as src, target.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
        staged.rename(destination)
    return destination / "case_space"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local case_space.tar.xz offline")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION,
                        help="New directory for case_space/ and LICENSES/ (default: test_data/msfr)")
    args = parser.parse_args()
    try:
        cases = prepare(args.destination, args.archive)
    except HTTPError as exc:
        parser.error(f"Zenodo returned HTTP {exc.code}. If the record is private, "
                     "supply --archive /path/to/case_space.tar.xz.")
    except (URLError, OSError, ValueError, tarfile.TarError) as exc:
        parser.error(str(exc))
    print(f"SensorFOAM cases ready in {cases.resolve()}")


if __name__ == "__main__":
    main()
