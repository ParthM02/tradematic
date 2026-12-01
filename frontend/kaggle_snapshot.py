"""Download and publish a local Kaggle replay snapshot."""

import errno
import fcntl
import filecmp
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from backend.recorder.config import REPO_ROOT

CACHE = REPO_ROOT / "backend/data/kaggle_snapshot"
DATASET_ID = re.compile(r"[\w-]+/[\w-]+", re.ASCII)
HOUR = re.compile(
    r"(webull|coinbase|markets|settlements|health)_(\d{8})T(?:[01]\d|2[0-3])"
    r"(?:\.compact\.jsonl\.zst|\.jsonl\.zst|\.jsonl\.gz)"
)
DAY_ARCHIVE = re.compile(r"(\d{8})\.tar")
log = logging.getLogger(__name__)


class SnapshotError(ValueError):
    pass


def read_json(name, root):
    try:
        return json.loads((root / name).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_json(name, value, root):
    # All writes are made while the import lock is held.
    temp = root / (name + ".tmp")
    temp.write_text(json.dumps(value))
    temp.replace(root / name)


def current_snapshot():
    root = CACHE
    manifest = read_json("current.json", root)
    dataset, version = manifest.get("dataset"), manifest.get("version")
    if isinstance(dataset, str) and DATASET_ID.fullmatch(dataset) and type(version) is int:
        path = root / dataset / str(version)
        if (path / "parquet").is_dir():
            return path
    return None


def _locked_file(root):
    handle = (root / "import.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        handle.close()
        raise
    return handle


def status():
    state = read_json("status.json", CACHE)
    if state.get("state") == "running":
        try:
            with _locked_file(CACHE):
                # The worker may have just published its final status and released the lock.
                state = read_json("status.json", CACHE)
                if state.get("state") == "running":
                    state = {"state": "failed", "message": "The import stopped. Click to retry."}
        except BlockingIOError:
            pass
    return state or {"state": "idle", **read_json("current.json", CACHE)}


def start():
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        handle = _locked_file(CACHE)
    except BlockingIOError:
        state = read_json("status.json", CACHE)
        return (
            state
            if state.get("state") == "running"
            else {"state": "running", "message": "A Kaggle import is starting…"}
        )
    with handle:
        state = {"state": "running", "message": "Checking the published Kaggle snapshot…"}
        write_json("status.json", state, CACHE)
        try:
            # The child keeps the lock even if Django reloads or the browser disconnects.
            process = subprocess.Popen(
                [sys.executable, "-m", "frontend.kaggle_snapshot", str(handle.fileno())],
                cwd=REPO_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(handle.fileno(),),
                start_new_session=True,
            )
        except OSError:
            state = {"state": "failed", "message": "Could not start the local Kaggle import."}
            write_json("status.json", state, CACHE)
        else:
            # Reap completed children in the development server.
            from threading import Thread

            Thread(target=process.wait, daemon=True).start()
        return state


def _latest_version(api, dataset):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

    request = ApiGetDatasetRequest()
    request.owner_slug, request.dataset_slug = dataset.split("/")
    with api.build_kaggle_client() as client:
        details = client.datasets.dataset_api_client.get_dataset(request)
    if not details.current_version_number:
        raise SnapshotError("Kaggle did not report a published dataset version.")
    return details.current_version_number, details.total_bytes


def _copy_hour(name, content, size, output, previous, archive_day=None):
    match = HOUR.fullmatch(PurePosixPath(name).name)
    if match is None:
        return False
    stream, day = match.groups()
    if archive_day and day != archive_day:
        raise SnapshotError("A recording was stored under a different UTC day in Kaggle.")
    dest = output / stream / day / PurePosixPath(name).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as file:
        shutil.copyfileobj(content, file, length=1 << 20)
    if dest.stat().st_size != size:
        raise SnapshotError("A Kaggle recording was truncated.")
    if previous:
        old = previous / dest.relative_to(output)
        if old.is_file() and filecmp.cmp(old, dest, shallow=False):
            dest.unlink()
            os.link(old, dest)
    return True


def _unpack(archive, output, previous=None):
    extracted = 0
    with zipfile.ZipFile(archive) as snapshot:
        for member in snapshot.infolist():
            if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16):
                continue
            name = PurePosixPath(member.filename).name
            day = DAY_ARCHIVE.fullmatch(name)
            if not day and not HOUR.fullmatch(name):
                continue
            with snapshot.open(member) as contents:
                if day:
                    with tarfile.open(fileobj=contents, mode="r|*") as archive_day:
                        for item in archive_day:
                            if item.isfile() and HOUR.fullmatch(PurePosixPath(item.name).name):
                                with archive_day.extractfile(item) as file:
                                    extracted += _copy_hour(
                                        item.name, file, item.size, output, previous, day.group(1)
                                    )
                else:
                    extracted += _copy_hour(
                        member.filename, contents, member.file_size, output, previous
                    )
    if not extracted:
        raise SnapshotError("The published Kaggle snapshot has no recorder hour files.")


def _prepare_replay(output, previous=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from backend.recorder.convert import convert_coinbase, convert_simple, convert_webull
    from backend.recorder.records import hour_files

    string, integer, price = pa.string(), pa.int64(), pa.float64()
    jobs = {
        "webull": (
            convert_webull,
            "wb_quote",
            [
                ("symbol", string),
                ("recv", integer),
                ("yes_bid", price),
                ("no_bid", price),
                ("yes_bid_sz", price),
                ("no_bid_sz", price),
            ],
        ),
        "coinbase": (
            convert_coinbase,
            "cb_ticker",
            [
                ("product", string),
                ("recv", integer),
                ("ts", integer),
                ("bid", price),
                ("ask", price),
            ],
        ),
        "markets": (
            convert_simple,
            "markets",
            [
                ("ticker", string),
                ("open_time", string),
                ("close_time", string),
                ("recv", integer),
            ],
        ),
        "settlements": (convert_simple, "settlements", [("ticker", string), ("result", string)]),
    }
    for stream, (convert, table_name, fields) in jobs.items():
        target = output / "parquet" / (table_name + ".parquet")
        schema = pa.schema(fields)
        columns = schema.names
        for path in hour_files(output, stream):
            destination = target / (path.name.split(".")[0] + ".parquet")
            if previous:
                old = previous / path.relative_to(output)
                old_parquet = previous / destination.relative_to(output)
                if old_parquet.is_file() and old.is_file() and path.samefile(old):
                    target.mkdir(parents=True, exist_ok=True)
                    os.link(old_parquet, destination)
                    continue
            frame = convert(path)[table_name]
            if frame.empty:
                continue
            if "type" in frame and stream in {"markets", "settlements"}:
                kind = "market" if stream == "markets" else "settlement"
                frame = frame[frame["type"] == kind]
            if frame.empty:
                continue
            table = pa.Table.from_pandas(
                frame.reindex(columns=columns), schema=schema, preserve_index=False
            )
            target.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, destination, compression="zstd")
        if not target.exists():
            raise SnapshotError(f"The published snapshot has no {table_name} records for replay.")

    latest_hour = hour_files(output, "webull")[-1].name.split(".")[0].removeprefix("webull_")
    return datetime.strptime(latest_hour, "%Y%m%dT%H").date().isoformat()


def import_snapshot(api, dataset, root, report):
    version, size = _latest_version(api, dataset)
    destination = root / dataset / str(version)
    metadata_file = destination / "snapshot.json"
    if metadata_file.exists():
        metadata = json.loads(metadata_file.read_text())
        message = f"Kaggle version {version} is already ready for replay."
    else:
        installed = read_json("current.json", root)
        previous = None
        if installed.get("dataset") == dataset and type(installed.get("version")) is int:
            previous = root / dataset / str(installed["version"])
        if size and shutil.disk_usage(root).free < size * (1 if previous else 2):
            raise SnapshotError(
                "Free up local disk space for the Kaggle download and its extracted files."
            )
        with tempfile.TemporaryDirectory(prefix=".staging-", dir=root) as work:
            staging = Path(work)
            report(f"Downloading Kaggle version {version}…")
            api.dataset_download_files(
                f"{dataset}/{version}", path=staging, quiet=True, unzip=False
            )
            archive = staging / (dataset.split("/")[-1] + ".zip")
            output = staging / "recordings"
            report(f"Preparing replay data from Kaggle version {version}…")
            _unpack(archive, output, previous)
            archive.unlink()
            latest_date = _prepare_replay(output, previous)
            metadata = {"dataset": dataset, "version": version, "latest_date": latest_date}
            (output / "snapshot.json").write_text(json.dumps(metadata))
            destination.parent.mkdir(parents=True, exist_ok=True)
            output.rename(destination)
        message = (
            f"Kaggle version {version} is ready for replay. "
            f"The latest recorded date is {metadata['latest_date']} UTC."
        )
    write_json("current.json", metadata, root)
    return {
        "state": "ready",
        "message": message,
        **metadata,
        "finished_at": datetime.now(UTC).isoformat(),
    }


def main(lock_fd):
    with os.fdopen(lock_fd, "a"):

        def report(message):
            write_json("status.json", {"state": "running", "message": message}, CACHE)

        try:
            dataset = os.environ.get("KAGGLE_DATASET", "").strip()
            if not DATASET_ID.fullmatch(dataset):
                raise SnapshotError(
                    "Set KAGGLE_DATASET to owner/dataset in the local Django environment."
                )
            try:
                from kaggle import api
            except ImportError:
                raise SnapshotError(
                    "Install the recorder dependencies with uv sync --group recorder."
                ) from None
            except SystemExit:
                raise SnapshotError(
                    "Configure Kaggle credentials for the local Django process."
                ) from None
            state = import_snapshot(api, dataset, CACHE, report)
        except SnapshotError as exc:
            state = {"state": "failed", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001 - don't expose authenticated URLs or credentials.
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                message = "The local disk ran out of space during the Kaggle import."
            else:
                message = "The Kaggle import failed. Check dataset access and local disk space, then retry."
            log.error("Kaggle import failed (%s)", type(exc).__name__)
            state = {"state": "failed", "message": message}
        write_json("status.json", state, CACHE)


if __name__ == "__main__":
    main(int(sys.argv[1]))
