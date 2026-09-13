from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import SpecEmbedding.utils.grouped_retrieval_batch as batch


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: object, *, text: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if text:
        path.write_text(str(value), encoding="utf-8")
    else:
        path.write_text(json.dumps(value), encoding="utf-8")


def _record(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": _sha(path)}


def _git_source(root: Path) -> tuple[Path, str]:
    entry = root / "grouped_retrieval_evaluation.py"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(
        """
import json
import os
import pathlib
import sys


def argument(flag):
    return pathlib.Path(sys.argv[sys.argv.index(flag) + 1])


operation = sys.argv[1]
output = argument('--output')
output.mkdir(parents=True)
(output / 'trace.json').write_text(json.dumps({
    'argv': sys.argv[1:],
    'cwd': os.getcwd(),
    'pythonpath': os.environ.get('PYTHONPATH'),
    'config': os.environ.get('SPECEMBEDDING_CONFIG'),
    'visible': os.environ.get('CUDA_VISIBLE_DEVICES'),
    'require_cuda': os.environ.get('SPECEMBEDDING_REQUIRE_CUDA'),
    'expected_cuda': os.environ.get('SPECEMBEDDING_EXPECTED_CUDA_DEVICE'),
    'runtime': os.environ.get('SPECEMBEDDING_RUNTIME_ROOT'),
    'tmpdir': os.environ.get('TMPDIR'),
}), encoding='utf-8')
if operation == 'predict':
    checkpoint = argument('--checkpoint')
    if 'fail' in checkpoint.name:
        raise SystemExit(7)
    (output / 'records.jsonl').write_text('', encoding='utf-8')
    (output / 'receipt.json').write_text(json.dumps({'state': 'complete_prediction_snapshot'}), encoding='utf-8')
elif operation == 'preflight':
    (output / 'receipt.json').write_text(json.dumps({'state': 'complete_formal_preflight'}), encoding='utf-8')
elif operation == 'audit':
    eligible = 'ineligible-output' not in str(output)
    audit = {
        'state': 'complete_independent_cpu_replay_audit', 'formal_report_eligible': eligible,
    }
    import hashlib
    audit_path = output / 'audit.json'
    audit_path.write_text(json.dumps(audit), encoding='utf-8')
    audit_sha = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    (output / 'receipt.json').write_text(json.dumps({
        **audit, 'state': 'complete_independent_cpu_replay_audit_receipt', 'audit_sha256': audit_sha,
    }), encoding='utf-8')
elif operation == 'summarize':
    (output / 'receipt.json').write_text(json.dumps({'state': 'complete_grouped_aggregation'}), encoding='utf-8')
elif operation == 'compare':
    (output / 'paired_changes.json').write_text(json.dumps({'state': 'complete_paired_comparison'}), encoding='utf-8')
else:
    raise SystemExit(8)
""".lstrip(),
        encoding="utf-8",
    )
    (root / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "batch@test.invalid"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Batch Test"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "--quiet", "-m", "fixture"], check=True)
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    return entry, commit


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fail: bool = False,
             ineligible_audit: bool = False) -> tuple[Path, dict[str, Path]]:
    source_root = tmp_path / "predictor-source"
    entry, commit = _git_source(source_root)
    monkeypatch.setattr(batch, "EXPECTED_PREDICTOR_COMMIT", commit)

    # Keep the synthetic external storage root short enough to exercise the
    # real AF_UNIX budget while retaining the production /data1 contract.
    storage_root = tmp_path.parent / (
        "s-" + hashlib.sha256(os.fsencode(str(tmp_path))).hexdigest()[:8]
    )
    storage_root.mkdir()
    params = tmp_path / "params.yaml"
    params.write_text("retrieval_validation:\n  top_k: [1, 5, 10, 20]\n", encoding="utf-8")
    manifest = tmp_path / "query_manifest.json"
    _write(manifest, {"queries": []})
    freeze = tmp_path / "selection_freeze.json"
    _write(freeze, {"state": "model_choices_frozen_before_test", "test_used_for_selection": False})

    inputs = {}
    for candidate_type in ("mass", "formula"):
        root = tmp_path / "inputs" / candidate_type
        _write(root / "index.pt", "index", text=True)
        _write(root / "receipt.json", {"state": "complete"})
        graph_cache = tmp_path / "caches" / candidate_type / "graph"
        fingerprint_cache = tmp_path / "caches" / candidate_type / "fingerprint"
        for cache_root in (graph_cache, fingerprint_cache):
            _write(cache_root / "manifest.json", {"state": "complete"})
            _write(cache_root / "audit.json", {"state": "complete"})
        inputs[candidate_type] = {
            "input_dir": str(root),
            "input_files": {"index": _record(root / "index.pt"), "receipt": _record(root / "receipt.json")},
            "caches": {
                "graph": {"path": str(graph_cache), "files": {
                    "manifest": _record(graph_cache / "manifest.json"), "audit": _record(graph_cache / "audit.json")}},
                "fingerprint": {"path": str(fingerprint_cache), "files": {
                    "manifest": _record(fingerprint_cache / "manifest.json"), "audit": _record(fingerprint_cache / "audit.json")}},
            },
        }

    models = []
    model_specs = (("parent", "gine"), ("fail_candidate", "fingerprint")) if fail else (
        ("parent", "gine"), ("fingerprint", "fingerprint"), ("fusion", "gine_fingerprint"))
    for model_id, model_type in model_specs:
        model_root = tmp_path / "models" / model_id
        checkpoint = model_root / ("fail_model_stage2.pth" if "fail" in model_id else "best_model_stage2.pth")
        selection = model_root / "alignment_selection.json"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(model_id.encode())
        # Existing GINE selection files use the legacy implicit type.  The
        # plan still carries an explicit model_type, while fingerprint and
        # fusion configs retain their explicit discriminator.
        model_config = ({"model_id": model_id} if model_type == "gine"
                        else {"type": model_type, "model_id": model_id})
        _write(selection, {"model_id": model_id, "model_config": model_config})
        models.append({"id": model_id, "model_type": model_type, "checkpoint": _record(checkpoint),
                       "selection": _record(selection), "selection_model_config": model_config})

    document = {
        "schema_version": 1,
        "kind": "grouped_retrieval_batch_plan",
        "predictor": {
            "root": str(source_root), "commit": commit, "entry": str(entry),
            "entry_sha256": _sha(entry), "params": _record(params),
        },
        "selection_freeze": _record(freeze),
        "manifest": _record(manifest),
        "inputs": inputs,
        "models": models,
        "comparisons": ([] if fail else [
            {"candidate_model_id": "fingerprint", "parent_model_id": "parent"},
            {"candidate_model_id": "fusion", "parent_model_id": "parent"},
        ]),
        "storage": {"storage_root": str(storage_root), "runtime_root": str(storage_root / "runtime")},
        "output_root": str(storage_root / ("failed-output" if fail else
                                            "ineligible-output" if ineligible_audit else "batch-output")),
        "gpu_pool": [0, 1], "guards": [],
        "admission": {"min_free_mib": 10_000, "max_utilization": 100, "poll_seconds": 30, "hold_seconds": 120},
    }
    plan = tmp_path / ("failed-plan.json" if fail else "plan.json")
    _write(plan, document)
    return plan, {"source": source_root, "entry": entry, "params": params}


def _fake_gpu(wait_calls: list[dict]):
    def pin(gpus):
        assert tuple(gpus) == (0, 1)
        return {"0": "GPU-0", "1": "GPU-1"}

    def wait(gpus, settings, pinned, **kwargs):
        wait_calls.append({"gpus": list(gpus), "settings": settings, "pinned": pinned, "kwargs": kwargs})
        return {"index": 0, "uuid": "GPU-0", "utilization_gpu_pct": 0, "memory_free_mib": 24_000}

    return pin, wait


def _good_snapshot(device, **_kwargs):
    index = int(device.rsplit(":", 1)[1])
    return {"index": index, "uuid": f"GPU-{index}", "utilization_gpu_pct": 0, "memory_free_mib": 24_000}, ""


def test_batch_uses_fixed_argv_isolated_cpu_gpu_env_and_gpu_admission_only(tmp_path, monkeypatch):
    plan, paths = _fixture(tmp_path, monkeypatch)
    waits = []
    pin, wait = _fake_gpu(waits)
    monkeypatch.setattr(batch, "gpu_snapshot", _good_snapshot)
    monkeypatch.setattr(batch, "_proc_identity", lambda pid: {"pid": str(pid), "state": "R", "starttime": "88"})
    status = batch.run_grouped_retrieval_batch(plan, pin_pool_fn=pin, wait_for_any_gpu_fn=wait)

    assert status["state"] == "complete"
    assert len(waits) == 6  # three model types, each with mass and formula prediction
    assert all(call["settings"].__dict__ == batch.GPU_SETTINGS for call in waits)
    stages = json.loads((Path(status["output"]) / "status.json").read_text())["stages"]
    assert sum(stage["name"].endswith("/gpu_admission") for stage in stages) == 6
    traces = list(Path(status["output"]).glob("models/**/trace.json"))
    assert len(traces) == 21  # 3 models x (2 preflight + 2 prediction + 2 audit) + 3 summaries
    for trace_path in traces:
        trace = json.loads(trace_path.read_text())
        assert trace["cwd"] == str(paths["source"])
        assert trace["pythonpath"] == str(paths["source"])
        assert trace["config"] == str(paths["params"])
        assert trace["runtime"]
        assert trace["tmpdir"]
        assert len(os.fsencode(trace["tmpdir"])) + batch.MP_SOCKET_PATH_SUFFIX_BYTES <= batch.AF_UNIX_PATH_MAX_BYTES
        operation = trace["argv"][0]
        if operation in ("preflight", "predict", "audit"):
            input_dir = Path(trace["argv"][trace["argv"].index("--input") + 1])
            index_path = Path(trace["argv"][trace["argv"].index("--index") + 1])
            assert index_path == input_dir / "index.pt"
        if operation in ("preflight", "predict"):
            checkpoint = Path(trace["argv"][trace["argv"].index("--checkpoint") + 1])
            model_type = "gine_fingerprint" if checkpoint.parent.name == "fusion" else checkpoint.parent.name
            if checkpoint.parent.name == "parent":
                model_type = "gine"
            has_graph = "--graph-cache" in trace["argv"]
            has_fingerprint = "--fingerprint-cache" in trace["argv"]
            assert (has_graph, has_fingerprint) == {
                "gine": (True, False), "fingerprint": (False, True),
                "gine_fingerprint": (True, True),
            }[model_type]
        if operation == "predict":
            assert trace["visible"] == "GPU-0"
            assert trace["require_cuda"] == "1"
            assert trace["expected_cuda"] == "cuda:0"
            assert trace["argv"][trace["argv"].index("--device") + 1] == "cuda:0"
        else:
            assert trace["visible"] == ""
            assert trace["require_cuda"] is None
            assert trace["expected_cuda"] is None
    assert all(stage["name"].split("/")[-1] != "predict" or "gpu_selection" in stage for stage in stages)
    assert any(stage["name"].startswith("compare/") for stage in stages)
    stage_records = [stage for stage in stages if "ipc_tmpdir" in stage]
    assert len(stage_records) == 23  # 21 model stages plus two CPU comparisons
    assert all(stage["environment"]["TMPDIR"] == stage["ipc_tmpdir"] for stage in stage_records)
    assert all(stage["runtime"] != stage["ipc_tmpdir"] for stage in stage_records)
    assert all(stage["ipc_socket_budget"]["max_socket_path_bytes"] <= batch.AF_UNIX_PATH_MAX_BYTES
               for stage in stage_records)


def test_batch_failure_records_child_identity_and_never_summarizes(tmp_path, monkeypatch):
    plan, _ = _fixture(tmp_path, monkeypatch, fail=True)
    waits = []
    pin, wait = _fake_gpu(waits)
    monkeypatch.setattr(batch, "gpu_snapshot", _good_snapshot)
    monkeypatch.setattr(batch, "_proc_identity", lambda pid: {"pid": str(pid), "state": "R", "starttime": "91"})
    with pytest.raises(batch.BatchError, match="exited with code 7"):
        batch.run_grouped_retrieval_batch(plan, pin_pool_fn=pin, wait_for_any_gpu_fn=wait)
    output = Path(json.loads(plan.read_text())["output_root"])
    status = json.loads((output / "status.json").read_text())
    assert status["state"] == "failed"
    failed = next(stage for stage in status["stages"] if stage["name"] == "fail_candidate/mass/predict")
    assert failed["returncode"] == 7
    assert failed["pid"] > 0 and failed["starttime"] == "91"
    assert len(waits) == 3  # parent mass/formula, then failing model mass only
    assert not (output / "models/fail_candidate/summary").exists()
    assert not list(output.glob("comparisons"))


def test_ineligible_cpu_audit_never_reaches_summary(tmp_path, monkeypatch):
    plan, _ = _fixture(tmp_path, monkeypatch, ineligible_audit=True)
    waits = []
    pin, wait = _fake_gpu(waits)
    monkeypatch.setattr(batch, "gpu_snapshot", _good_snapshot)
    monkeypatch.setattr(batch, "_proc_identity", lambda pid: {"pid": str(pid), "state": "R", "starttime": "92"})

    with pytest.raises(batch.BatchError, match="formal-report eligible"):
        batch.run_grouped_retrieval_batch(plan, pin_pool_fn=pin, wait_for_any_gpu_fn=wait)

    output = Path(json.loads(plan.read_text())["output_root"])
    status = json.loads((output / "status.json").read_text())
    assert status["state"] == "failed"
    failed = next(stage for stage in status["stages"] if stage["name"] == "parent/mass/audit")
    assert failed["state"] == "failed"
    assert "formal-report eligible" in failed["error"]["message"]
    assert len(waits) == 1
    assert not (output / "models/parent/summary").exists()
    assert not list(output.glob("models/*/formula"))


def test_gpu_final_recheck_rejects_drop_before_prediction_child(tmp_path, monkeypatch):
    plan, _ = _fixture(tmp_path, monkeypatch)
    waits = []
    pin, wait = _fake_gpu(waits)

    def low_snapshot(device, **_kwargs):
        index = int(device.rsplit(":", 1)[1])
        return {
            "index": index, "uuid": f"GPU-{index}", "utilization_gpu_pct": 0,
            "memory_free_mib": 9_999,
        }, ""

    monkeypatch.setattr(batch, "gpu_snapshot", low_snapshot)
    monkeypatch.setattr(batch, "_proc_identity", lambda pid: {"pid": str(pid), "state": "R", "starttime": "93"})

    with pytest.raises(batch.BatchError, match="no longer satisfies admission"):
        batch.run_grouped_retrieval_batch(plan, pin_pool_fn=pin, wait_for_any_gpu_fn=wait)

    output = Path(json.loads(plan.read_text())["output_root"])
    status = json.loads((output / "status.json").read_text())
    assert status["state"] == "failed"
    predict = next(stage for stage in status["stages"] if stage["name"] == "parent/mass/predict")
    assert predict["state"] == "failed"
    assert "pid" not in predict
    assert not (output / "models/parent/mass/prediction/receipt.json").exists()
    assert len(waits) == 1


def test_batch_rejects_existing_output_and_plan_mutation(tmp_path, monkeypatch):
    plan, _ = _fixture(tmp_path, monkeypatch)
    waits = []
    pin, wait = _fake_gpu(waits)
    monkeypatch.setattr(batch, "gpu_snapshot", _good_snapshot)
    monkeypatch.setattr(batch, "_proc_identity", lambda pid: {"pid": str(pid), "state": "R", "starttime": "77"})
    batch.run_grouped_retrieval_batch(plan, pin_pool_fn=pin, wait_for_any_gpu_fn=wait)
    with pytest.raises(FileExistsError, match="existing output"):
        batch.run_grouped_retrieval_batch(plan, pin_pool_fn=pin, wait_for_any_gpu_fn=wait)

    binding = batch.load_batch_plan(plan)
    payload = json.loads(plan.read_text())
    payload["gpu_pool"] = [1, 0]
    plan.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(batch.BatchError, match="plan changed"):
        batch.verify_plan_unchanged(binding)


def test_plan_changed_during_load_is_rejected(tmp_path, monkeypatch):
    plan, _ = _fixture(tmp_path, monkeypatch)
    original_verify_bindings = batch._verify_bindings

    def verify_then_modify(document):
        result = original_verify_bindings(document)
        payload = json.loads(plan.read_text())
        payload["gpu_pool"] = [1, 0]
        plan.write_text(json.dumps(payload), encoding="utf-8")
        return result

    monkeypatch.setattr(batch, "_verify_bindings", verify_then_modify)
    with pytest.raises(batch.BatchError, match="plan changed during load"):
        batch.load_batch_plan(plan)


def test_ipc_budget_uses_stable_short_stage_mapping_and_rejects_long_paths(tmp_path, monkeypatch):
    plan, _ = _fixture(tmp_path, monkeypatch)
    document = json.loads(plan.read_text())
    runtime_root = Path(document["storage"]["runtime_root"])
    first = runtime_root / "parent" / "mass" / "predict"
    second = runtime_root / "parent" / "formula" / "predict"

    first_ipc = batch._stage_ipc_tmpdir(document, first)
    assert first_ipc == batch._stage_ipc_tmpdir(document, first)
    assert first_ipc != batch._stage_ipc_tmpdir(document, second)
    budget = batch._ipc_socket_budget(first_ipc)
    assert budget["socket_suffix_bytes"] == len(b"/pymp-XXXXXXXX/listener-XXXXXXXX")
    assert budget["max_socket_path_bytes"] <= batch.AF_UNIX_PATH_MAX_BYTES

    too_long = Path("/tmp") / ("x" * 100)
    with pytest.raises(batch.BatchError, match=r"AF_UNIX IPC path budget exceeded.*bytes"):
        batch._ipc_socket_budget(too_long)

    at_limit = Path("/" + ("x" * (batch.AF_UNIX_PATH_MAX_BYTES - batch.MP_SOCKET_PATH_SUFFIX_BYTES - 1)))
    assert len(os.fsencode(str(at_limit))) + batch.MP_SOCKET_PATH_SUFFIX_BYTES == batch.AF_UNIX_PATH_MAX_BYTES
    assert batch._ipc_socket_budget(at_limit)["max_socket_path_bytes"] == batch.AF_UNIX_PATH_MAX_BYTES
    over_limit = Path("/" + ("x" * (batch.AF_UNIX_PATH_MAX_BYTES - batch.MP_SOCKET_PATH_SUFFIX_BYTES)))
    with pytest.raises(batch.BatchError, match=r"AF_UNIX IPC path budget exceeded"):
        batch._ipc_socket_budget(over_limit)

    non_ascii = Path("/" + ("é" * 36) + "x")
    assert len(os.fsencode(str(non_ascii))) == batch.AF_UNIX_PATH_MAX_BYTES - batch.MP_SOCKET_PATH_SUFFIX_BYTES - 1
    assert batch._ipc_socket_budget(non_ascii)["tmpdir_bytes"] == len(os.fsencode(str(non_ascii)))


def test_long_ipc_path_fails_before_first_child_launch(tmp_path, monkeypatch):
    plan, _ = _fixture(tmp_path, monkeypatch)
    waits = []
    pin, wait = _fake_gpu(waits)
    launched = []
    monkeypatch.setattr(batch, "_stage_ipc_tmpdir", lambda *_args: Path("/tmp") / ("x" * 100))

    def forbidden_popen(*args, **kwargs):
        launched.append((args, kwargs))
        raise AssertionError("child launch must be gated by the IPC path budget")

    with pytest.raises(batch.BatchError, match="AF_UNIX IPC path budget exceeded"):
        batch.run_grouped_retrieval_batch(
            plan, popen_factory=forbidden_popen, pin_pool_fn=pin, wait_for_any_gpu_fn=wait,
        )
    assert not launched
    assert not waits
    status = json.loads((Path(json.loads(plan.read_text())["output_root"]) / "status.json").read_text())
    failed = next(stage for stage in status["stages"] if stage["name"] == "parent/mass/preflight")
    assert failed["state"] == "failed"
    assert "AF_UNIX IPC path budget exceeded" in failed["error"]["message"]


def test_short_ipc_tmpdir_allows_real_spawn_torch_tensor_transfer(tmp_path):
    pytest.importorskip("torch")
    storage_root = tmp_path.parent / (
        "spawn-s-" + hashlib.sha256(os.fsencode(str(tmp_path))).hexdigest()[:8]
    )
    storage_root.mkdir()
    document = {"storage": {"storage_root": str(storage_root)}}
    logical_runtime = storage_root / "runtime" / "r4_parent" / "formula" / "predict"
    ipc_tmpdir = batch._stage_ipc_tmpdir(document, logical_runtime)
    ipc_tmpdir.mkdir(parents=True)
    assert ipc_tmpdir.is_relative_to(storage_root)
    script = tmp_path / "spawn_tensor_transfer.py"
    script.write_text(textwrap.dedent(
        """
        import multiprocessing as mp
        import torch

        def receive(in_queue, out_queue):
            value = in_queue.get(timeout=10)
            out_queue.put((tuple(value.shape), str(value.dtype), float(value.sum())))

        if __name__ == "__main__":
            context = mp.get_context("spawn")
            in_queue = context.Queue()
            out_queue = context.Queue()
            child = context.Process(target=receive, args=(in_queue, out_queue))
            child.start()
            try:
                in_queue.put(torch.arange(16, dtype=torch.float32))
                observed = out_queue.get(timeout=10)
                if observed != ((16,), "torch.float32", 120.0):
                    raise RuntimeError(f"unexpected tensor transfer: {observed!r}")
            finally:
                if child.is_alive():
                    child.terminate()
                child.join(timeout=5)
                in_queue.cancel_join_thread()
                out_queue.cancel_join_thread()
        """
    ).lstrip(), encoding="utf-8")
    env = os.environ.copy()
    env["TMPDIR"] = str(ipc_tmpdir)
    try:
        budget = batch._ipc_socket_budget(ipc_tmpdir)
        assert budget["max_socket_path_bytes"] <= batch.AF_UNIX_PATH_MAX_BYTES
        result = subprocess.run(
            [sys.executable, str(script)], env=env, capture_output=True, text=True,
            check=False, timeout=20,
        )
    finally:
        shutil.rmtree(ipc_tmpdir, ignore_errors=True)
    if result.returncode != 0 and "Operation not permitted" in result.stderr:
        pytest.skip("test environment disallows AF_UNIX socket binding")
    assert result.returncode == 0, result.stderr
