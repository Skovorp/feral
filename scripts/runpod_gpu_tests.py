"""Rent a GPU for one exact commit, collect diagnostics, and always delete it.

Only the controller needs the RunPod secret; the pod receives public source code.
Creation is never blindly retried: a lost response is reconciled by a unique name.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import signal
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import uuid

API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
GPUS = ("NVIDIA RTX A5000", "NVIDIA GeForce RTX 3090", "NVIDIA RTX A6000",
        "NVIDIA L4", "NVIDIA A40", "NVIDIA GeForce RTX 4090")
TRANSIENT = {408, 425, 429, 500, 502, 503, 504}
GPU_UNHEALTHY = 78  # Distinct from pytest exit codes; only this failure gets a fresh host.


class ApiError(RuntimeError):
    def __init__(self, status):
        self.status = status
        super().__init__(f"RunPod HTTP {status}")


class Client:
    def __init__(self, key, opener=urlopen, sleep=time.sleep):
        self.key, self.opener, self.sleep = key, opener, sleep

    def request(self, method, route, body=None, retry=True):
        request = Request(API + route, method=method,
                          data=None if body is None else json.dumps(body).encode(),
                          headers={"Authorization": f"Bearer {self.key}",
                                   "Content-Type": "application/json"})
        for attempt in range(4 if retry else 1):
            try:
                with self.opener(request, timeout=30) as response:
                    raw = response.read()
                return json.loads(raw) if raw else None
            except HTTPError as exc:
                error = ApiError(exc.code)
                if exc.code not in TRANSIENT:
                    raise error from None
            except (URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                error = ApiError("transport/invalid response")
            if not retry or attempt == 3:
                raise error from None
            self.sleep(2 ** (attempt + 1))


def pod_command(repo, sha):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("REPO must be owner/name")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("SHA must be a full commit ID")
    setup = f"""
echo cuda-preflight > /gpu-tests.phase
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.ones(8, device="cuda").sum().item()); torch.cuda.synchronize()' || exit {GPU_UNHEALTHY}
echo setup > /gpu-tests.phase
apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=60 update
apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=60 install -y --no-install-recommends git ffmpeg
mkdir /feral && cd /feral
git init && git remote add origin https://github.com/{repo}.git
for attempt in 1 2 3; do
  timeout 180 git fetch --depth=1 origin {sha} && break
  test "$attempt" != 3 || exit 1
  sleep 5
done
git checkout --detach FETCH_HEAD
git rev-parse HEAD > /gpu-tests.commit
test "$(cat /gpu-tests.commit)" = {sha}
python -m pip install --retries 5 --timeout 60 -r requirements.txt
python -m pip install --retries 5 --timeout 60 . pytest pytest-timeout==2.4.0
python -m pip freeze > /gpu-tests.environment
nvidia-smi >> /gpu-tests.environment
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.ones(8, device="cuda").sum().item()); torch.cuda.synchronize(); print(torch.cuda.get_device_name())' || exit {GPU_UNHEALTHY}
"""
    # A cold inference test downloads 1.5 GB before training and processing the
    # video folder. Give that real work room, within the suite's 45-minute limit.
    # Stack dumps distinguish slow kernels from blocked downloads.
    return f"""
export PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30
(
  set -e
  echo setup > /gpu-tests.phase
  timeout --kill-after=30 900 bash -ceu {shlex.quote(setup)}
  echo tests > /gpu-tests.phase
  cd /feral
  timeout --kill-after=30 2700 python -u -m pytest tests -v \\
    --timeout=1200 --timeout-method=thread -o faulthandler_timeout=180 \\
    --junitxml=/gpu-tests.junit.xml
) > /gpu-tests.log 2>&1
echo $? > /gpu-tests.exit
echo done > /gpu-tests.phase
sleep infinity
"""


def matching_pods(client, name):
    matches, cursors = [], set()
    route = "/pods"
    while True:
        page = client.request("GET", route)
        if not isinstance(page, dict) or not isinstance(page.get("pods"), list):
            raise RuntimeError("Unexpected RunPod list response")
        matches.extend(pod["id"] for pod in page["pods"] if pod.get("name") == name)
        pagination = page.get("pagination", {})
        if not pagination.get("hasNextPage"):
            return matches
        cursor = pagination.get("nextCursor")
        if not cursor or cursor in cursors:
            raise RuntimeError("Invalid RunPod pagination cursor")
        cursors.add(cursor)
        route = "/pods?" + urlencode({"cursor": cursor})


def create_pod(client, name, command, sleep=time.sleep, gpus=GPUS):
    for cloud in ("SECURE", "COMMUNITY"):
        for gpu in gpus:
            body = {"name": name, "image": IMAGE, "cloud": cloud, "disk": 40,
                    "gpu": {"id": gpu, "count": 1, "minCudaVersion": "12.8"},
                    "entrypoint": ["/bin/bash", "-c"], "cmd": [command]}
            try:
                pod = client.request("POST", "/pods", body, retry=False)
                if not isinstance(pod, dict) or not pod.get("id"):
                    raise ApiError("missing pod ID")
                print(f"Created {pod['id']}: {gpu} on {cloud}", flush=True)
                return pod["id"]
            except ApiError as exc:
                if exc.status in (401, 403):
                    raise
                if exc.status in (400, 409, 429):
                    print(f"GPU unavailable: {gpu} on {cloud} ({exc})", flush=True)
                    sleep(2)
                    continue
                # A timeout/5xx may have created a billable pod. Recover it;
                # never issue another POST that could create a duplicate.
                for _ in range(3):
                    sleep(10)
                    matches = matching_pods(client, name)
                    if len(matches) == 1:
                        return matches[0]
                    if len(matches) > 1:
                        raise RuntimeError("Multiple pods for this run; cleanup required")
                raise RuntimeError("Pod creation response lost; refusing duplicate rental") from exc
    raise RuntimeError("No GPU capacity available")


def delete_pods(client, name, pod_id=None):
    # Lookup catches pods created just before a runner interruption.
    errors = []
    try:
        ids = set(matching_pods(client, name))
    except (ApiError, RuntimeError) as exc:
        ids = set()
        errors.append(str(exc))
    if pod_id:
        ids.add(pod_id)
    for target in sorted(ids):
        try:
            client.request("DELETE", f"/pods/{target}")
            print(f"Deleted pod {target}", flush=True)
        except ApiError as exc:
            if exc.status != 404:
                errors.append(str(exc))
    if errors:
        raise RuntimeError("Pod cleanup failed: " + "; ".join(errors))


def snapshot(client, pod_id, offset):
    code = """
import json, pathlib
def read(name):
    p = pathlib.Path('/gpu-tests.' + name)
    return p.read_text(errors='replace') if p.exists() else ''
p = pathlib.Path('/gpu-tests.log')
with p.open('rb') if p.exists() else open('/dev/null', 'rb') as f:
    f.seek(OFFSET)
    log = f.read(1000000).decode(errors='replace')
    offset = f.tell()
print(json.dumps(dict(phase=read('phase').strip(), commit=read('commit').strip(),
    exit=read('exit').strip(), log=log, offset=offset,
    size=p.stat().st_size if p.exists() else 0,
    junit=read('junit.xml') if read('exit') else '',
    environment=read('environment') if read('exit') else '')))
""".replace("OFFSET", str(offset))
    response = client.request("POST", f"/pods/{pod_id}/exec", {"command": ["python", "-c", code]})
    try:
        result = json.loads(response["stdout"])
        if not all(key in result for key in ("phase", "commit", "exit", "log", "offset", "size")):
            raise ValueError()
        return result
    except (TypeError, KeyError, ValueError):
        raise RuntimeError("Invalid pod status response") from None


def monitor(client, pod_id, sha, output, clock=time.monotonic, sleep=time.sleep):
    started = last_contact = clock()
    ready = False
    offset = 0
    phase = "boot"
    while clock() - started < 60 * 60:
        try:
            status = snapshot(client, pod_id, offset)
        except (ApiError, RuntimeError) as exc:
            if isinstance(exc, ApiError) and exc.status in (401, 403):
                raise
            if clock() - last_contact > (180 if ready else 300):
                raise TimeoutError("Lost contact with GPU pod" if ready else "GPU pod boot timed out") from exc
            print(f"Waiting for pod ({phase}): {exc}", flush=True)
            sleep(15)
            continue
        last_contact = clock()
        ready = True
        phase = status["phase"] or "boot"
        if status["commit"] and status["commit"] != sha:
            raise RuntimeError(f"Pod checked out {status['commit']}, expected {sha}")
        if status["log"]:
            with (output / "gpu-tests.log").open("a") as log:
                log.write(status["log"])
            print(status["log"], end="", flush=True)
        offset = status["offset"]
        if status["exit"] and offset >= status["size"]:
            for key, filename in (("junit", "junit.xml"), ("environment", "environment.txt")):
                if status.get(key):
                    (output / filename).write_text(status[key])
            code = int(status["exit"])
            if code == 0 and status["commit"] != sha:
                raise RuntimeError("Successful run did not report the expected source commit")
            return code
        print(f"GPU phase: {phase}; elapsed {int(clock() - started)}s", flush=True)
        sleep(15 if offset >= status["size"] else 0)
    raise TimeoutError("GPU job exceeded 60 minutes")


def export_env(key, value):
    if os.environ.get("GITHUB_ENV"):
        with open(os.environ["GITHUB_ENV"], "a") as env:
            env.write(f"{key}={value}\n")


def run_attempt(client, name, command, sha, output, gpus):
    output.mkdir(parents=True, exist_ok=True)
    export_env("RUNPOD_JOB_NAME", name)
    export_env("RUNPOD_POD_ID", "")
    pod_id = None
    result = {"source_commit": sha, "job_name": name, "exit_code": 1}
    try:
        pod_id = create_pod(client, name, command, gpus=gpus)
        export_env("RUNPOD_POD_ID", pod_id)
        result["pod_id"] = pod_id
        result["exit_code"] = monitor(client, pod_id, sha, output)
        return result["exit_code"]
    except BaseException as exc:
        result["error"] = str(exc)
        raise
    finally:
        try:
            delete_pods(client, name, pod_id)
            result["cleanup"] = "complete"
        except Exception as exc:
            result["cleanup"] = str(exc)
            if result["exit_code"] == 0:
                result["exit_code"] = 1
            raise
        finally:
            (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise RuntimeError("RUNPOD_API_KEY is missing")
    client = Client(key)
    if args.cleanup:
        name = os.environ.get("RUNPOD_JOB_NAME")
        if name:
            delete_pods(client, name, os.environ.get("RUNPOD_POD_ID"))
        return 0
    sha = os.environ["SHA"]
    command = pod_command(os.environ["REPO"], sha)
    prefix = f"feral-ci-{os.environ.get('GITHUB_RUN_ID', 'local')}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    output = Path(os.environ.get("GPU_RESULTS_DIR", "gpu-results"))
    for attempt in range(2):
        name = f"{prefix}-{uuid.uuid4().hex[:8]}"
        # After an unhealthy host, try a different GPU pool first.
        gpus = GPUS[attempt:] + GPUS[:attempt]
        code = run_attempt(client, name, command, sha, output / f"attempt-{attempt + 1}", gpus)
        if code != GPU_UNHEALTHY:
            return code
        print("CUDA preflight failed; pod deleted. Trying a different GPU pool." if attempt == 0
              else "CUDA preflight failed twice; refusing to run GPU tests on CPU.", flush=True)
    return GPU_UNHEALTHY


def interrupted(signum, _frame):
    raise InterruptedError(f"Runner interrupted by signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"GPU CI failed: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
