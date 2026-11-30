"""Run a resumable, single-GPU measurement in an independent, contention-free process."""
import argparse
import fcntl
from contextlib import ExitStack
import os
import subprocess
import time
from pathlib import Path

import pynvml


def run_exclusive(command, lock_path, env=None, device=0):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device)

    def pids():
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        return {entry.pid for entry in procs}

    # ddot and independent workstation studies can use separate cooperative
    # leases. Acquire both before creating any CUDA context, in a fixed order.
    environment = os.environ if env is None else env
    workstation = environment.get("GEOT_WORKSTATION_LEASE")
    paths = [lock_path]
    if workstation and Path(workstation).resolve() != lock_path.resolve():
        paths.append(Path(workstation))
    with ExitStack() as stack:
        for path in paths:
            handle_file = stack.enter_context(path.open("a+"))
            fcntl.flock(handle_file, fcntl.LOCK_EX)
        while True:
            while pids():
                time.sleep(2)
            child = subprocess.Popen(command, env=env)
            try:
                while child.poll() is None:
                    running = pids()
                    if child.pid in running and running - {child.pid}:
                        print("Releasing context for another GPU process; will resume", flush=True)
                        child.terminate()
                        child.wait()
                        break
                    time.sleep(0.2)
                else:
                    if child.returncode == 75:
                        continue
                    if child.returncode:
                        raise subprocess.CalledProcessError(child.returncode, command)
                    return
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        p.error("expected a command after --")
    run_exclusive(command,args.lock)
