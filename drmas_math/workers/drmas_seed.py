"""Process-local deterministic settings for the DrMAS math comparison."""
import os

_seeded_pid = None


def seed_worker(role):
    global _seeded_pid
    if _seeded_pid == os.getpid():
        return
    from msprobe.pytorch import seed_all

    seed_all(seed=1234, mode=True, rm_dropout=True)
    _seeded_pid = os.getpid()
    print(f"DrMAS msprobe seed=1234 mode=True rm_dropout=True role={role} pid={_seeded_pid}", flush=True)
