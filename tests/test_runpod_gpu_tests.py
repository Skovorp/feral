"""Failure paths must not leak paid pods, change commits, or hide test failures."""
import io
import json
import subprocess
import sys
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest

from scripts import runpod_gpu_tests as gpu

SHA = "a" * 40


def page(pods=(), cursor=None):
    return {"pods": list(pods), "pagination": {"hasNextPage": cursor is not None, "nextCursor": cursor}}


def fake_clock():
    now = [0]
    return lambda: now[0], lambda seconds: now.__setitem__(0, now[0] + seconds)


@pytest.mark.parametrize("failure", [HTTPError("url", 503, "busy", {}, None),
                                     URLError("reset"), TimeoutError(), b"invalid JSON"])
def test_transient_requests_retry_with_a_timeout(failure):
    first = io.BytesIO(failure) if isinstance(failure, bytes) else failure
    opener = Mock(side_effect=[first, io.BytesIO(b'{"ok": true}')])
    sleep = Mock()
    client = gpu.Client("secret", opener=opener, sleep=sleep)
    assert client.request("GET", "/pods") == {"ok": True}
    assert opener.call_count == 2
    assert opener.call_args.kwargs["timeout"] == 30
    sleep.assert_called_once_with(2)


def test_auth_failure_is_not_retried_or_exposed():
    opener = Mock(side_effect=HTTPError("url", 401, "secret", {}, None))
    with pytest.raises(gpu.ApiError, match="401") as error:
        gpu.Client("secret", opener=opener).request("GET", "/pods")
    assert "secret" not in str(error.value)
    assert opener.call_count == 1


def test_transport_retry_is_bounded():
    opener = Mock(side_effect=TimeoutError())
    with pytest.raises(gpu.ApiError):
        gpu.Client("key", opener=opener, sleep=lambda _: None).request("GET", "/pods")
    assert opener.call_count == 4


def test_lost_creation_response_recovers_without_duplicate_rental():
    client = Mock()
    client.request.side_effect = [gpu.ApiError(504), page(), page([{"id": "ours", "name": "job"}])]
    assert gpu.create_pod(client, "job", "command", sleep=lambda _: None) == "ours"
    calls = client.request.call_args_list
    assert sum(call.args[0] == "POST" for call in calls) == 1
    assert calls[0].kwargs == {"retry": False}


def test_ambiguous_creation_never_tries_a_second_gpu():
    client = Mock()
    client.request.side_effect = [gpu.ApiError(500), page(), page(), page()]
    with pytest.raises(RuntimeError, match="refusing duplicate"):
        gpu.create_pod(client, "job", "command", sleep=lambda _: None)
    assert sum(call.args[0] == "POST" for call in client.request.call_args_list) == 1


def test_capacity_rejection_tries_another_gpu():
    client = Mock()
    client.request.side_effect = [gpu.ApiError(409), {"id": "ours"}]
    assert gpu.create_pod(client, "job", "command", sleep=lambda _: None) == "ours"
    first, second = client.request.call_args_list
    assert first.args[2]["gpu"]["id"] != second.args[2]["gpu"]["id"]


def test_cleanup_is_idempotent_and_only_touches_this_job():
    client = Mock()
    client.request.side_effect = [page([{"id": "ours", "name": "job"},
                                      {"id": "other", "name": "another-job"}]), gpu.ApiError(404)]
    gpu.delete_pods(client, "job", "ours")
    assert client.request.call_args.args == ("DELETE", "/pods/ours")
    assert client.request.call_count == 2


def test_cleanup_finds_owned_pods_across_pages():
    client = Mock()
    client.request.side_effect = [page([{"id": "other", "name": "another-job"}], cursor="next/+"),
                                  page([{"id": "ours", "name": "job"}]), None]
    gpu.delete_pods(client, "job")
    assert client.request.call_args_list[1].args == ("GET", "/pods?cursor=next%2F%2B")
    assert client.request.call_args.args == ("DELETE", "/pods/ours")


def test_invalid_pagination_cannot_loop_forever():
    client = Mock()
    client.request.return_value = page(cursor="repeated")
    with pytest.raises(RuntimeError, match="pagination"):
        gpu.matching_pods(client, "job")
    assert client.request.call_count == 2


def test_cleanup_deletes_known_pod_even_if_listing_fails():
    client = Mock()
    client.request.side_effect = [gpu.ApiError(503), None]
    with pytest.raises(RuntimeError, match="cleanup failed"):
        gpu.delete_pods(client, "job", "ours")
    assert client.request.call_args.args == ("DELETE", "/pods/ours")


def status(**kwargs):
    return dict(phase="tests", commit=SHA, exit="", log="", offset=0, size=0, **kwargs)


@pytest.mark.parametrize("exit_code", [0, 1, 2, 124])
def test_test_failures_are_propagated_without_rerunning(monkeypatch, tmp_path, exit_code):
    result = status()
    result.update(exit=str(exit_code), log="test output\n", offset=12, size=12,
                  junit="<testsuites/>", environment="torch==2.8")
    probe = Mock(return_value=result)
    monkeypatch.setattr(gpu, "snapshot", probe)
    assert gpu.monitor(Mock(), "pod", SHA, tmp_path) == exit_code
    assert probe.call_count == 1
    assert (tmp_path / "gpu-tests.log").read_text() == "test output\n"
    assert (tmp_path / "junit.xml").read_text() == "<testsuites/>"


@pytest.mark.parametrize("actual", ["b" * 40, ""])
def test_wrong_or_unverified_commit_cannot_pass(monkeypatch, tmp_path, actual):
    result = status()
    result.update(exit="0", commit=actual)
    monkeypatch.setattr(gpu, "snapshot", Mock(return_value=result))
    with pytest.raises(RuntimeError, match="commit|expected"):
        gpu.monitor(Mock(), "pod", SHA, tmp_path)


def test_boot_wait_is_bounded(monkeypatch, tmp_path):
    clock, sleep = fake_clock()
    monkeypatch.setattr(gpu, "snapshot", Mock(side_effect=gpu.ApiError(503)))
    with pytest.raises(TimeoutError, match="boot"):
        gpu.monitor(Mock(), "pod", SHA, tmp_path, clock=clock, sleep=sleep)
    assert clock() <= 315


def test_lost_pod_contact_does_not_wait_for_entire_job_timeout(monkeypatch, tmp_path):
    clock, sleep = fake_clock()
    probe = Mock(side_effect=[status()] + [gpu.ApiError(503)] * 20)
    monkeypatch.setattr(gpu, "snapshot", probe)
    with pytest.raises(TimeoutError, match="Lost contact"):
        gpu.monitor(Mock(), "pod", SHA, tmp_path, clock=clock, sleep=sleep)
    assert clock() <= 195


def test_running_job_has_an_overall_deadline(monkeypatch, tmp_path):
    clock, sleep = fake_clock()
    monkeypatch.setattr(gpu, "snapshot", Mock(return_value=status()))
    with pytest.raises(TimeoutError, match="exceeded"):
        gpu.monitor(Mock(), "pod", SHA, tmp_path, clock=clock, sleep=sleep)
    assert clock() == 3600


def test_cleanup_failure_cannot_report_success(monkeypatch, tmp_path):
    monkeypatch.delenv("GITHUB_ENV", raising=False)
    monkeypatch.setattr(gpu, "create_pod", Mock(return_value="pod"))
    monkeypatch.setattr(gpu, "monitor", Mock(return_value=0))
    monkeypatch.setattr(gpu, "delete_pods", Mock(side_effect=RuntimeError("delete failed")))
    with pytest.raises(RuntimeError, match="delete failed"):
        gpu.run_attempt(Mock(), "job", "command", SHA, tmp_path, gpu.GPUS)
    assert json.loads((tmp_path / "result.json").read_text())["exit_code"] != 0


@pytest.mark.parametrize("failure", [TimeoutError("hung"), InterruptedError("cancelled")])
def test_controller_cleans_up_and_saves_failure_result(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(sys, "argv", ["runner"])
    for key, value in {"RUNPOD_API_KEY": "key", "REPO": "Skovorp/feral", "SHA": SHA,
                       "GPU_RESULTS_DIR": str(tmp_path), "GITHUB_ENV": str(tmp_path / "env")}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(gpu, "Client", Mock())
    monkeypatch.setattr(gpu, "create_pod", Mock(return_value="pod"))
    monkeypatch.setattr(gpu, "monitor", Mock(side_effect=failure))
    cleanup = Mock()
    monkeypatch.setattr(gpu, "delete_pods", cleanup)
    with pytest.raises(type(failure)):
        gpu.main()
    assert cleanup.call_args.args[2] == "pod"
    result = json.loads((tmp_path / "attempt-1" / "result.json").read_text())
    assert result["source_commit"] == SHA
    assert result["exit_code"] != 0
    assert result["cleanup"] == "complete"
    assert "RUNPOD_JOB_NAME=" in (tmp_path / "env").read_text()


def test_snapshot_reads_real_log_offsets_and_completion_files(tmp_path):
    prefix = str(tmp_path / "gpu-tests.")
    (tmp_path / "gpu-tests.log").write_text("old\nnew\n")
    (tmp_path / "gpu-tests.commit").write_text(SHA + "\n")
    (tmp_path / "gpu-tests.exit").write_text("1\n")
    (tmp_path / "gpu-tests.junit.xml").write_text("<testsuites/>")
    def request(method, route, body):
        code = body["command"][2].replace("/gpu-tests.", prefix)
        output = subprocess.check_output([sys.executable, "-c", code], text=True)
        return {"stdout": output}
    client = Mock()
    client.request.side_effect = request
    result = gpu.snapshot(client, "pod", 4)
    assert result["log"] == "new\n"
    assert result["offset"] == result["size"] == 8
    assert result["exit"] == "1"
    assert result["commit"] == SHA
    assert result["junit"] == "<testsuites/>"


@pytest.mark.parametrize("codes,expected_attempts", [([78, 0], 2), ([78, 78], 2), ([1], 1), ([0], 1)])
def test_only_cuda_preflight_failure_rents_a_second_host(monkeypatch, codes, expected_attempts):
    monkeypatch.setattr(sys, "argv", ["runner"])
    for key, value in {"RUNPOD_API_KEY": "key", "REPO": "Skovorp/feral", "SHA": SHA}.items():
        monkeypatch.setenv(key, value)
    run = Mock(side_effect=codes)
    monkeypatch.setattr(gpu, "run_attempt", run)
    assert gpu.main() == codes[-1]
    assert run.call_count == expected_attempts
    if expected_attempts == 2:
        first, second = run.call_args_list
        assert first.args[1] != second.args[1]  # Unique ownership for cleanup.
        assert first.args[-1][0] != second.args[-1][0]


@pytest.mark.parametrize("repo,sha", [("bad; echo token", SHA), ("owner/repo", "main"),
                                     ("owner/repo", SHA + "; false")])
def test_untrusted_source_inputs_are_rejected(repo, sha):
    with pytest.raises(ValueError):
        gpu.pod_command(repo, sha)


def test_remote_command_has_valid_shell_syntax():
    subprocess.run(["bash", "-n"], input=gpu.pod_command("Skovorp/feral", SHA),
                   text=True, check=True)
