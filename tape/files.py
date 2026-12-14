"""File helpers shared across the package."""

from __future__ import annotations

import os
import stat
from pathlib import Path


def write_atomic(path: Path, text: str) -> None:
    """Write via a temp file and rename, so readers and a killed job never leave half a file at path.

    Always UTF-8: the dashboard declares that charset, and a scheduled job's locale may be ASCII.

    A symlink at path is written through: the file it points to is replaced and the link stays.
    Renaming over the link itself would turn it into a plain file and leave the target stale.

    An existing file keeps its permissions; a new one gets the umask default. The temp file would
    otherwise bring the job's umask with it, and a dashboard opened up with chmod 644 would go back to
    600 on the next scheduled run.

    Raises OSError on failure, with any existing file at path untouched.
    """
    # Non-strict, so a dangling link still resolves to the file it should create.
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode: int | None = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = None
    tmp = path.with_name(_temp_name(path.name))
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            if mode is not None:
                os.fchmod(f.fileno(), mode)
            f.write(text)
            f.flush()
            # Without this the rename can reach the journal before the data, and a crash leaves path empty.
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


# The longest file name, in bytes, that ext4, XFS, APFS and most other filesystems accept.
NAME_MAX = 255


def _temp_name(name: str) -> str:
    """`.{name}.{pid}.tmp`, with name shortened so the whole thing fits in NAME_MAX bytes.

    The temp file sits beside the target, so a target name close to the limit would otherwise give a temp
    name the filesystem refuses, and the write would fail naming a file the caller never asked for. The cut
    falls on a character boundary, so a multi-byte name stays valid UTF-8.
    """
    suffix = f".{os.getpid()}.tmp"
    room = NAME_MAX - 1 - len(suffix)
    encoded = os.fsencode(name)
    if len(encoded) > room:
        name = encoded[:room].decode("utf-8", errors="ignore")
    return f".{name}{suffix}"


def _fsync_dir(folder: Path) -> None:
    """Make a rename in folder durable. Best effort: some platforms and filesystems can't open or sync a folder."""
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
