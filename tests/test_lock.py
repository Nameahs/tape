import subprocess
import sys

import pytest

from tape.lock import (
    DigestBusy,
    PendingBusy,
    PipelineBusy,
    digest_lock,
    is_locked,
    lock_path,
    pending_lock,
    pipeline_lock,
)


def test_lock_file_sits_next_to_the_database(tmp_path):
    # resolve(): tmp_path itself may sit under a symlink (/var -> /private/var on macOS).
    assert lock_path(tmp_path / "tape.db") == tmp_path.resolve() / "tape.db.lock"


def test_a_symlinked_store_shares_the_real_stores_lock(tmp_path):
    real = tmp_path / "data" / "tape.db"
    real.parent.mkdir()
    real.touch()
    link = tmp_path / "tape.db"
    link.symlink_to(real)
    with pipeline_lock(link), pytest.raises(PipelineBusy), pipeline_lock(real):
        pass


def test_a_store_under_a_symlinked_folder_shares_the_real_stores_lock(tmp_path):
    # The store needn't exist yet: the first `tape run` creates it.
    real_dir = tmp_path / "data"
    real_dir.mkdir()
    link_dir = tmp_path / "linked"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    with pipeline_lock(real_dir / "tape.db"), pytest.raises(PipelineBusy), pipeline_lock(link_dir / "tape.db"):
        pass


def test_second_holder_is_refused_until_released(tmp_path):
    db = tmp_path / "data" / "tape.db"
    with pipeline_lock(db):
        assert lock_path(db).exists()
        with pytest.raises(PipelineBusy), pipeline_lock(db):
            pass
    with pipeline_lock(db):
        pass


def test_lock_is_released_when_the_block_raises(tmp_path):
    db = tmp_path / "tape.db"
    with pytest.raises(RuntimeError), pipeline_lock(db):
        raise RuntimeError("pass failed")
    with pipeline_lock(db):
        pass


def test_lock_is_held_across_processes(tmp_path):
    db = tmp_path / "tape.db"
    probe = (
        "import sys\n"
        "from tape.lock import PipelineBusy, pipeline_lock\n"
        "try:\n"
        "    with pipeline_lock(sys.argv[1]):\n"
        "        pass\n"
        "except PipelineBusy:\n"
        "    sys.exit(3)\n"
    )
    with pipeline_lock(db):
        held = subprocess.run([sys.executable, "-c", probe, str(db)])
    free = subprocess.run([sys.executable, "-c", probe, str(db)])
    assert held.returncode == 3
    assert free.returncode == 0


def test_is_locked_reports_a_held_lock_and_leaves_it_free(tmp_path):
    db = tmp_path / "tape.db"
    assert not is_locked(db)
    with pipeline_lock(db):
        assert is_locked(db)
    assert not is_locked(db)
    # The probe released what it took.
    with pipeline_lock(db):
        pass


def test_is_locked_ignores_a_lock_file_left_by_a_dead_process(tmp_path):
    db = tmp_path / "tape.db"
    code = "import sys\nfrom tape.lock import pipeline_lock\nwith pipeline_lock(sys.argv[1]):\n    pass\n"
    subprocess.run([sys.executable, "-c", code, str(db)], check=True)
    assert lock_path(db).exists()
    assert not is_locked(db)


def test_is_locked_sees_a_lock_held_by_another_process(tmp_path):
    db = tmp_path / "tape.db"
    code = (
        "import sys\n"
        "from tape.lock import pipeline_lock\n"
        "with pipeline_lock(sys.argv[1]):\n"
        "    print('held', flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code, str(db)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        assert is_locked(db)
    finally:
        proc.communicate("\n", timeout=10)
    assert not is_locked(db)


def test_digest_lock_sits_next_to_the_database(tmp_path):
    assert lock_path(tmp_path / "tape.db", ".digest.lock") == tmp_path.resolve() / "tape.db.digest.lock"


def test_digest_lock_refuses_a_second_sender(tmp_path):
    db_path = tmp_path / "tape.db"
    with digest_lock(db_path), pytest.raises(DigestBusy):
        with digest_lock(db_path):
            pass
    with digest_lock(db_path):  # released once the first sender is done
        pass


def test_digest_and_pipeline_locks_are_independent(tmp_path):
    # A digest mustn't wait on a pass that may run for an hour, nor a pass on a digest.
    db_path = tmp_path / "tape.db"
    with pipeline_lock(db_path), digest_lock(db_path):
        assert is_locked(db_path)
    with digest_lock(db_path):
        assert not is_locked(db_path)


def test_pending_lock_refuses_a_second_claimer(tmp_path):
    db_path = tmp_path / "tape.db"
    with pending_lock(db_path), pytest.raises(PendingBusy):
        with pending_lock(db_path):
            pass
    with pending_lock(db_path):  # released once the first claimer is done
        pass


def test_pending_lock_is_independent_of_the_others(tmp_path):
    # Claiming briefs mustn't wait on an hour-long pass or a digest send.
    db_path = tmp_path / "tape.db"
    with pipeline_lock(db_path), digest_lock(db_path), pending_lock(db_path):
        pass
