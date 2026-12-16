# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import signal
import subprocess
import sys
from pathlib import Path


def run_test_script(folder, test_filename):
    dir_path = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    # Ensure functional test scripts run from the repo root.
    # Many scripts rely on relative paths like `examples/...` and also do `$(pwd)`.
    # If pytest is invoked from a different (or problematic) cwd (e.g., stale NFS/autofs),
    # inheriting that cwd can make `pwd`/getcwd() block and the test appears to "hang".
    repo_root = os.path.dirname(dir_path)
    test_file_path = os.path.join(dir_path, "functional_tests", folder, test_filename)

    # Check if -s flag was passed to pytest and propagate it to the bash script
    env = os.environ.copy()
    if "-s" in sys.argv or "--capture=no" in sys.argv:
        env["PYTEST_PROPAGATE_S"] = "1"

    p = subprocess.Popen(
        ["bash", test_file_path],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )

    output_lines = []
    try:
        for line in p.stdout:
            decoded = line.decode("utf-8", errors="replace")
            output_lines.append(decoded)
            sys.stdout.write(decoded)
            sys.stdout.flush()
        p.wait()
        if p.returncode != 0:
            tail = "".join(output_lines[-50:])
            raise AssertionError(
                f"Script {test_filename} failed with exit code {p.returncode}.\n--- last 50 lines of output ---\n{tail}"
            )
    finally:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass


def run_torchrun_test(args: list[str], env: dict[str, str], log_path: Path, timeout: int) -> None:
    """Launch a single-node test and let torchrun reap its separate worker sessions on timeout."""
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--max-restarts=0", *args]
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise AssertionError(f"torchrun exceeded {timeout}s. Log at {log_path}\n{log_path.read_text()}") from error
        finally:
            if process.poll() is None:
                # SIGKILL on the launcher alone leaves ranks running in their own process groups.
                process.terminate()
                try:
                    process.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    assert returncode == 0, f"torchrun exit {returncode}. Log at {log_path}\n{log_path.read_text()}"
