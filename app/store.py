"""Durable per-session state on a persistent data volume.

One directory per session, one JSON file per session:

    <root>/<session_id>/session.json

The file holds *both* the decoding progress (next seq, counters, CTC state and
the retained PCM tail) *and* the receipt of the last committed block.  They are
serialised into one record and published with fsync + ``os.replace`` so a
crash leaves either the previous commit or the new one -- never a half block
whose progress was saved but whose receipt was lost (or vice versa).

Only the retained tail (at most ``RETAINED_FRAMES`` frames) is written; the
full audio stream is never persisted.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

STATE_VERSION = 1
STATE_FILENAME = "session.json"


class StoreError(Exception):
    """Base class for state-directory failures."""


class SessionStore:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    def path_for(self, session_id: str) -> Path:
        return self.root / session_id / STATE_FILENAME

    def write(self, record: dict) -> None:
        """Atomically publish one complete session commit.

        Raises ``OSError`` if the record could not be made durable.  Callers
        must treat that as "nothing was committed" and keep their previous
        in-memory progress.
        """
        session_id = record["session_id"]
        directory = self.root / session_id
        directory.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(
            prefix=".session-", suffix=".tmp", dir=directory
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path_for(session_id))
        except BaseException:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
        # The rename is already visible; fsync of the directory is a
        # best-effort durability improvement.  A failure here must not make
        # the caller think the commit did not happen, because the file is in
        # place and later reads will see it.
        self._fsync_directory(directory)

    def load_all(self) -> list[dict]:
        """Load every readable session record.

        A malformed record (or an interrupted temporary file) is skipped and
        left on disk for inspection; it never prevents the service from
        starting.
        """
        records: list[dict] = []
        if not self.root.is_dir():
            return records
        for entry in sorted(self.root.iterdir()):
            if not entry.is_dir():
                continue
            path = entry / STATE_FILENAME
            if not path.is_file():
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("skipping unreadable session state %s: %s", path, exc)
                continue
            if not isinstance(record, dict) or record.get("session_id") != entry.name:
                logger.warning("skipping inconsistent session state %s", path)
                continue
            records.append(record)
        return records

    def delete(self, session_id: str) -> None:
        """Remove a session directory.  Missing directories are ignored."""
        directory = self.root / session_id
        try:
            shutil.rmtree(directory)
        except FileNotFoundError:
            return

    def _fsync_directory(self, directory: Path) -> None:
        try:
            dir_fd = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)
