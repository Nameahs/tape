"""Process-wide locks on a store: one so two pipeline passes never work on it at once, and separate
ones so two digest sends, or two agent turns claiming filings to brief, never take the same filings."""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

PIPELINE_SUFFIX = ".lock"
DIGEST_SUFFIX = ".digest.lock"
PENDING_SUFFIX = ".pending.lock"


class LockBusy(Exception):
    """Another process holds this lock; the message is the lock file's path."""


class PipelineBusy(LockBusy):
    """Another process holds the pipeline lock for this store."""


class DigestBusy(LockBusy):
    """Another process is sending the digest for this store."""


class PendingBusy(LockBusy):
    """Another process is claiming filings to brief for this store."""


def lock_path(db_path: Path, suffix: str = PIPELINE_SUFFIX) -> Path:
    """`<db><suffix>` next to the real store. Resolved, so a store reached through a symlink locks the
    same file as its target; non-strict, so a store that doesn't exist yet still gets a lock."""
    db_path = Path(db_path).resolve()
    return db_path.with_name(db_path.name + suffix)


@contextmanager
def pipeline_lock(db_path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `<db>.lock` for the duration of the block.

    The lock is non-blocking: if another `tape run` or `tape backfill` holds it, PipelineBusy is
    raised at once instead of queueing behind a pass that may take an hour. flock is released by
    the OS when the process exits, so a crash or a killed job can't leave a stale lock behind.
    """
    with _flock(lock_path(Path(db_path)), PipelineBusy):
        yield


@contextmanager
def digest_lock(db_path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `<db>.digest.lock` while a digest is read, sent and marked.

    Separate from the pipeline lock, so a digest never waits on an hour-long pass, and non-blocking
    like it: a second sender gets DigestBusy at once rather than sending the same rows after the first.
    """
    with _flock(lock_path(Path(db_path), DIGEST_SUFFIX), DigestBusy):
        yield


@contextmanager
def pending_lock(db_path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `<db>.pending.lock` while `tape pending --claim` reads and claims.

    Held only for the query and the claim, not while the agent writes and sends its briefs, so it is
    released in milliseconds; a second claimer gets PendingBusy rather than the same rows.
    """
    with _flock(lock_path(Path(db_path), PENDING_SUFFIX), PendingBusy):
        yield


@contextmanager
def _flock(path: Path, busy: type[LockBusy]) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise busy(str(path)) from e
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def is_locked(db_path: Path) -> bool:
    """Whether a pipeline run holds the lock for this store right now.

    Takes the lock and drops it at once, so a run that starts in that instant finds it busy and skips
    one pass; reading the store never needs it. A lock file left by a dead process doesn't count:
    the OS released its flock when the process exited.
    """
    try:
        with pipeline_lock(db_path):
            return False
    except PipelineBusy:
        return True
