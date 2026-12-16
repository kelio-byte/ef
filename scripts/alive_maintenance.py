"""Maintain idle GPU keepers in training_runs/alive_maintenance.

All launchers share gpu<N>.lock and gpu<N>.json with this guard. A registered
worker keeps its GPU lease while it is starting, even before CUDA is initialized.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CONTROL = Path(os.environ.get("EFRETRO_GPU_LOCK_DIR", ROOT / "training_runs/alive_maintenance"))
PYTHON = ROOT.parent / "new_env/bin/python"
CHILDREN = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        return None


def matches(pid, started):
    return started is not None and identity(pid) == started


def alive_pids(gpu):
    found = []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit() or identity(int(directory.name)) is None:
            continue
        try:
            argv = [os.fsdecode(a) for a in (directory / "cmdline").read_bytes().split(b"\0") if a]
            if any(Path(a).name == f"alive-{gpu}.py" for a in argv):
                found.append(int(directory.name))
        except OSError:
            continue
    return found


def compute_pids(gpu):
    uuid = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout.strip()
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    return sorted(
        int(parts[1]) for line in result.stdout.splitlines()
        if len(parts := [x.strip() for x in line.split(",")]) == 2 and parts[0] == uuid
    )


@contextmanager
def lock(name):
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / name).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def reconcile(gpu):
    with lock(f"gpu{gpu}.lock"):
        owned = CHILDREN.get(gpu)
        if owned is not None and owned.poll() is not None:
            CHILDREN.pop(gpu)
        lease = read(CONTROL / f"gpu{gpu}.json", {})
        existing = alive_pids(gpu)
        if len(existing) > 1:
            raise RuntimeError(f"GPU{gpu} has duplicate alive processes: {existing}")
        if matches(lease.get("child_pid", -1), lease.get("child_identity")):
            return dict(stage="actual_work", pid=lease["child_pid"], kind=lease.get("kind"),
                        alive_pids=existing)
        if existing:
            pid = existing[0]
        else:
            actual = compute_pids(gpu)
            if actual:
                return dict(stage="external_work", host_pids=actual)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            with (CONTROL / f"alive_gpu{gpu}.log").open("a") as log:
                child = subprocess.Popen(
                    [str(PYTHON), "-u", str(ROOT / f"alive-{gpu}.py")], cwd=ROOT, env=env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            CHILDREN[gpu] = child
            time.sleep(3)
            if child.poll() is not None:
                raise RuntimeError(f"GPU{gpu} alive exited with code {child.returncode}")
            pid = child.pid
        write(CONTROL / f"gpu{gpu}.json", dict(
            physical_gpu=gpu, kind="idle", child_pid=-1, child_identity=None, updated_at=now(),
        ))
        return dict(stage="alive_running", pid=pid, identity=identity(pid), target_utilization_percent=77)


def run(gpus, interval):
    running = True

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with lock("maintenance.lock"):
        started = now()
        previous = {}
        while running:
            states = {}
            for gpu in gpus:
                try:
                    state = reconcile(gpu)
                except BlockingIOError:
                    state = dict(stage="handoff_locked")
                except Exception as error:
                    state = dict(stage="error", error=repr(error))
                states[str(gpu)] = state
                write(CONTROL / f"alive_gpu{gpu}.json", dict(physical_gpu=gpu, updated_at=now(), **state))
                if state != previous.get(gpu):
                    print(json.dumps(dict(at=now(), gpu=gpu, **state), ensure_ascii=False), flush=True)
                    previous[gpu] = state
            write(CONTROL / "maintenance.json", dict(
                stage="running", pid=os.getpid(), identity=identity(os.getpid()), started_at=started,
                updated_at=now(), control_dir=str(CONTROL), gpus=states, interval_seconds=interval,
            ))
            deadline = time.monotonic() + interval
            while running and time.monotonic() < deadline:
                time.sleep(min(0.2, max(0, deadline - time.monotonic())))
        write(CONTROL / "maintenance.json", dict(
            stage="stopped", pid=os.getpid(), started_at=started, updated_at=now(),
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "status"], nargs="?", default="run")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    if args.interval <= 0 or len(args.gpus) != len(set(args.gpus)):
        parser.error("Use a positive interval and distinct GPU indices")
    if args.mode == "status":
        state = read(CONTROL / "maintenance.json", {})
        state["process_alive"] = matches(state.get("pid", -1), state.get("identity"))
        print(json.dumps(state, ensure_ascii=False, indent=2))
    else:
        run(args.gpus, args.interval)
