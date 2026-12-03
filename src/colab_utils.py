"""Forward child-process output through notebook prints instead of inherited FDs."""
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_script(repo, script, *args, log_dir=None):
    command = [sys.executable, "-u", str(Path(repo) / "scripts" / script), *map(str, args)]
    log_path = None
    if log_dir is not None:
        folder = Path(log_dir)
        folder.mkdir(parents=True, exist_ok=True)
        log_path = folder / f"{Path(script).stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    print("Ejecutando:", subprocess.list2cmdline(command), flush=True)
    if log_path:
        print("Log:", log_path, flush=True)
    log = log_path.open("w", encoding="utf-8") if log_path else None
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            if log:
                log.write(line)
        returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    finally:
        process.stdout.close()
        if log:
            log.close()
