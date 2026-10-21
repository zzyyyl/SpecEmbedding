import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from SpecEmbedding.utils import a33_completion_leaf as leaf


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def _repo(root, files):
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Synthetic Test")
    _git(root, "config", "user.email", "synthetic@example.invalid")
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "fixture")
    return _git(root, "rev-parse", "HEAD")


def _audit_runner(source, changed_non_audit=False):
    helper_value = 24 if changed_non_audit else 23
    if source == "producer":
        return '''def untouched_runner_helper():
    return 23

def audit_alignment():
    manifest = status = None
    if score_pool_enabled:
        manifest = json.loads((args.output_root / "inputs_and_commands.json").read_text())
        status = json.loads((args.output_root / "status.json").read_text())
    return audit_candidate_training(
        directory, stage, input_path, settings, seed,
        **({"selection": selection, "manifest": manifest, "status": status} if score_pool_enabled else {}),
    )
'''.replace("return 23", f"return {helper_value}", 1)
    return f'''def untouched_runner_helper():
    return {helper_value}

def audit_alignment():
    manifest = status = None
    manifest_path = args.output_root / "inputs_and_commands.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    if score_pool_enabled:
        status = json.loads((args.output_root / "status.json").read_text())
    return audit_candidate_training(
        directory, stage, input_path, settings, seed,
        selection=selection,
        manifest=manifest,
        **({{"status": status}} if score_pool_enabled else {{}}),
    )
'''


def _candidate_audit_source(auditor, changed_non_audit=False):
    helper_value = 18 if changed_non_audit else 17
    if not auditor:
        return '''def unchanged_candidate_training():
    return 17

def audit_candidate_training(settings, record, hashes, path, digest, sha256_file):
    if settings is None or record is None:
        raise ValueError("legacy audit")
    if any(sha256_file(path) != digest for path, digest in hashes.items()):
        raise ValueError("input changed")
    return record
'''
    return f'''def _candidate_graph_cache_declared(*args):
    return True

def _verify_candidate_graph_cache_audit(*args):
    return None

def unchanged_candidate_training():
    return {helper_value}

def audit_candidate_training(settings, record, hashes, path, digest, sha256_file):
    cache_declared, _ = _candidate_graph_cache_declared()
    if cache_declared:
        raise ValueError("cache path unsupported")
    if cache_declared or settings is None or record is None:
        raise ValueError("legacy audit")
    candidate_graph_cache_binding, candidate_graph_cache_hashes, candidate_graph_cache_state = (
        _verify_candidate_graph_cache_audit()
    )
    if candidate_graph_cache_binding is not None:
        record = dict(record)
    hashes.update(candidate_graph_cache_hashes)
    cache_payload_paths = set(candidate_graph_cache_hashes)
    if any(sha256_file(path) != digest for path, digest in hashes.items() if path not in cache_payload_paths):
        raise ValueError("input changed")
    if candidate_graph_cache_state is not None:
        record = dict(record)
    return record
'''


def _optimization_audit_source(auditor, changed_non_audit=False):
    helper_value = 25 if changed_non_audit else 23
    if not auditor:
        context = '{"selection": selection, "manifest": manifest, "status": status}'
        explicit = ""
    else:
        context = '{"status": status}'
        explicit = "selection=selection, manifest=manifest,"
    return f'''def untouched_optimization_helper():
    return {helper_value}

def audit_optimization_run():
    return audit_candidate_training(
        directory, stage, input_path, settings, seed,
        {explicit}
        **({context} if enabled else {{}}),
    )
'''


def _source_roots(tmp_path, *, changed_train=False, changed_candidate=False,
                  changed_optimization=False, changed_runner=False):
    producer_common = {"train_align.py": "training stays fixed\n"}
    auditor_common = {"train_align.py": "different training source\n" if changed_train else "training stays fixed\n"}
    producer = _repo(tmp_path / "producer", {
        **producer_common,
        "SpecEmbedding/utils/candidate_training.py": _candidate_audit_source(False),
        "SpecEmbedding/utils/optimization_audit.py": _optimization_audit_source(False),
        "run_massspecgym_v15.py": _audit_runner("producer"),
        "tests/test_fixture.py": "producer test\n",
    })
    auditor = _repo(tmp_path / "auditor", {
        **auditor_common,
        "SpecEmbedding/utils/candidate_training.py": _candidate_audit_source(True, changed_candidate),
        "SpecEmbedding/utils/optimization_audit.py": _optimization_audit_source(True, changed_optimization),
        "run_massspecgym_v15.py": _audit_runner("auditor", changed_runner),
        "run_a33_completion_leaf.py": "new audit leaf\n",
        "SpecEmbedding/utils/a33_completion_leaf.py": "new audit helper\n",
        "tests/test_fixture.py": "updated tests\n",
    })
    return tmp_path / "producer", producer, tmp_path / "auditor", auditor


def _proc_stat(state, *, pid, ppid=1, sid=None, starttime=456):
    fields = [state, str(ppid), str(pid), str(pid if sid is None else sid)] + ["0"] * 16
    fields[19] = str(starttime)
    return f"{pid} (synthetic task) {' '.join(fields)}\n"


def _hash(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _guard_receipt(*, pid=999_999_991, exit_code=0):
    return {
        "receipt_type": "process_boundary_terminal",
        "terminal_state": "completed",
        "training_completion_claim": False,
        "payload_exit_code": exit_code,
        "cleanup_verified": True,
        "guards_intact": True,
        "cleanup_errors": [],
        "supervisor_pid": 76543,
        "main_identity": {"pid": pid, "ppid": 76543, "sid": pid, "starttime": 456, "state": "S"},
        "sentinel_exit_code": 0,
        "sentinel_cleanup_verified": True,
        "exec_permitted": True,
        "main_pdeathsig": "SIGKILL",
        "worker_pdeathsig": "SIGKILL",
        "budget": leaf.TRAINING_BUDGET,
    }


def test_runtime_source_equivalence_allows_only_the_audit_handoff_delta(tmp_path):
    producer, producer_commit, auditor, auditor_commit = _source_roots(tmp_path)

    report = leaf._verify_runtime_source_equivalence(
        producer, auditor, producer_commit=producer_commit, auditor_commit=auditor_commit,
    )
    assert report["state"] == "verified_non_audit_runtime_source_equivalence"
    assert report["runner_diff_scope"] == "audit_alignment manifest/context wiring only"

    non_audit_producer, non_audit_commit, non_audit_auditor, non_audit_auditor_commit = _source_roots(
        tmp_path / "bad", changed_train=True,
    )
    with pytest.raises(leaf.CompletionLeafError, match="non-audit runtime source differs"):
        leaf._verify_runtime_source_equivalence(
            non_audit_producer, non_audit_auditor,
            producer_commit=non_audit_commit, auditor_commit=non_audit_auditor_commit,
        )

    for changed, message in (
        ({"changed_candidate": True}, "candidate_training.py differs"),
        ({"changed_optimization": True}, "optimization_audit.py differs"),
        ({"changed_runner": True}, "run_massspecgym_v15.py differs"),
    ):
        roots = _source_roots(tmp_path / message.split(".")[0], **changed)
        with pytest.raises(leaf.CompletionLeafError, match=message):
            leaf._verify_runtime_source_equivalence(
                roots[0], roots[2], producer_commit=roots[1], auditor_commit=roots[3],
            )


def test_candidate_cache_helpers_are_present_only_in_auditor_source(tmp_path):
    producer = tmp_path / "producer-candidate-training.py"
    auditor = tmp_path / "auditor-candidate-training.py"
    producer.write_text(_candidate_audit_source(False), encoding="utf-8")
    auditor.write_text(_candidate_audit_source(True), encoding="utf-8")
    expected_helpers = frozenset({"_candidate_graph_cache_declared", "_verify_candidate_graph_cache_audit"})

    assert leaf._normalized_candidate_training_source(
        producer, expected_helpers=frozenset(),
    ) == leaf._normalized_candidate_training_source(auditor, expected_helpers=expected_helpers)
    with pytest.raises(leaf.CompletionLeafError, match="source role"):
        leaf._normalized_candidate_training_source(producer, expected_helpers=expected_helpers)
    with pytest.raises(leaf.CompletionLeafError, match="source role"):
        leaf._normalized_candidate_training_source(auditor, expected_helpers=frozenset())


def test_memory_boundary_requires_exact_live_pid_starttime_sid_and_rlimits(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    (proc / "321").mkdir(parents=True)
    (proc / "321" / "stat").write_text(_proc_stat("S", pid=321), encoding="ascii")
    environment = {
        "SPECEMBED_MEMORY_BUDGET_PROTOCOL": "1",
        "SPECEMBED_MEMORY_BUDGET_MAIN_PID": "321",
        "SPECEMBED_MEMORY_BUDGET_MAIN_STARTTIME": "456",
        "SPECEMBED_MEMORY_BUDGET_MAIN_SID": "321",
        "SPECEMBED_MEMORY_BUDGET_MAIN_AS_LIMIT_BYTES": str(leaf.CPU_BUDGET["main_as_bytes"]),
        "SPECEMBED_MEMORY_BUDGET_MAIN_DATA_LIMIT_BYTES": str(leaf.CPU_BUDGET["main_data_bytes"]),
        "SPECEMBED_MEMORY_BUDGET_WORKER_DATA_LIMIT_BYTES": str(leaf.CPU_BUDGET["worker_data_bytes"]),
    }
    limits = {
        leaf.resource.RLIMIT_AS: (leaf.CPU_BUDGET["main_as_bytes"], leaf.CPU_BUDGET["main_as_bytes"]),
        leaf.resource.RLIMIT_DATA: (leaf.CPU_BUDGET["main_data_bytes"], leaf.CPU_BUDGET["main_data_bytes"]),
    }
    monkeypatch.setattr(leaf.os, "getsid", lambda _pid: 321)
    result = leaf._verify_current_memory_boundary(
        env=environment, pid=321, proc_root=proc, getrlimit=lambda which: limits[which],
    )
    assert result["identity"] == {"pid": 321, "state": "S", "ppid": 1, "sid": 321, "starttime": 456}
    limits[leaf.resource.RLIMIT_DATA] = (4 * 1024**3, 4 * 1024**3)
    with pytest.raises(leaf.CompletionLeafError, match="RLIMIT_DATA"):
        leaf._verify_current_memory_boundary(
            env=environment, pid=321, proc_root=proc, getrlimit=lambda which: limits[which],
        )


def test_training_guard_requires_exit_zero_intact_guards_and_host_visible_termination(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    pid = 12345
    (proc / str(pid)).mkdir(parents=True)
    (proc / str(pid) / "stat").write_text(_proc_stat("Z", pid=pid, starttime=456), encoding="ascii")
    monkeypatch.setattr(leaf.socket, "gethostname", lambda: "a33-host")
    receipt = _guard_receipt(pid=pid)
    proof = leaf._verify_training_main_inactive(receipt, proc_root=proc, hostname="a33-host")
    assert proof["visibility"] == "same_identity_zombie"
    assert proof["terminal"] is True

    (proc / str(pid) / "stat").write_text(_proc_stat("S", pid=pid, starttime=456), encoding="ascii")
    with pytest.raises(leaf.CompletionLeafError, match="still active"):
        leaf._verify_training_main_inactive(receipt, proc_root=proc, hostname="a33-host")

    guard_path = tmp_path / "guard.json"
    bad = _guard_receipt(pid=999_999_992, exit_code=1)
    _write_json(guard_path, bad)
    with pytest.raises(leaf.CompletionLeafError, match="exit 0"):
        leaf._verify_training_guard(guard_path, _hash(guard_path), hostname="a33-host")


def test_wrapper_chain_binds_all_memory_limits_and_dedicated_storage_runtime(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    for name in ("run_with_memory_budget.py", "run_with_storage.py", leaf.NEW_LEAF_FILE):
        (root / name).write_text("# synthetic wrapper\n", encoding="utf-8")
    storage = tmp_path / "storage"
    runtime = storage / "runtime" / "leaf"
    run = storage / "runs" / "producer"
    guard_output = storage / "audits" / "leaf_guard"
    output = storage / "audits" / "completion"
    for path in (storage, runtime, run, guard_output):
        path.mkdir(parents=True, exist_ok=True)
    leaf_args = ["--run-root", str(run), "--output-root", str(output)]
    memory_command = [
        sys.executable, str(root / "run_with_memory_budget.py"),
        "--main-as-mib", "32768", "--main-data-mib", "16384",
        "--task-rss-stop-mib", "24576", "--min-host-memavailable-mib", str(321 * 1024),
        "--max-owned-children", "4", "--worker-data-mib", "8192",
        "--output-dir", str(guard_output), "--",
        sys.executable, str(root / "run_with_storage.py"),
        "--storage-root", str(storage), "--runtime-root", str(runtime), "--",
        sys.executable, str(root / leaf.NEW_LEAF_FILE), *leaf_args,
    ]
    proc = tmp_path / "proc"
    (proc / "789").mkdir(parents=True)
    (proc / "789" / "cmdline").write_bytes(b"\x00".join(item.encode() for item in memory_command) + b"\x00")
    environment = {
        "SPECEMBEDDING_STORAGE_ROOT": str(storage),
        "SPECEMBEDDING_DATA_ROOT": str(storage),
        "SPECEMBEDDING_RUNTIME_ROOT": str(runtime),
    }
    result = leaf._verify_protected_wrapper_chain(
        [str(root / leaf.NEW_LEAF_FILE), *leaf_args], pid=321, ppid=789, proc_root=proc,
        environ=environment, auditor_root=root, run_root=run, output_root=output,
        expected_leaf_args=leaf_args,
    )
    assert result["memory_budget"]["max_owned_children"] == 4
    assert result["storage"] == {"root": str(storage), "runtime_root": str(runtime)}

    memory_command[memory_command.index("24576")] = "4096"
    (proc / "789" / "cmdline").write_bytes(b"\x00".join(item.encode() for item in memory_command) + b"\x00")
    with pytest.raises(leaf.CompletionLeafError, match="task-rss-stop"):
        leaf._verify_protected_wrapper_chain(
            [str(root / leaf.NEW_LEAF_FILE), *leaf_args], pid=321, ppid=789, proc_root=proc,
            environ=environment, auditor_root=root, run_root=run, output_root=output,
            expected_leaf_args=leaf_args,
        )


def _completion_chain_fixture(
    tmp_path,
    monkeypatch,
    *,
    state="Z",
    start_state="R",
    include_terminal=True,
    terminal_state="leaf_exited_pending_completion_audit",
    terminal_exit_code=0,
    wrong_guard_pid=False,
    dispatch_state=None,
    producer_commit=None,
    bad_guard_prior_failure=False,
    old_guard_fix=False,
    omit_old_guard_fix=False,
    extra_old_exception=False,
    extra_restart_exception=False,
):
    producer_commit = producer_commit or leaf.PRODUCER_COMMIT
    profile = leaf._producer_profile(producer_commit)
    storage_root = tmp_path / "storage"
    audit_root = storage_root / profile["audit_directory"]
    run_root = storage_root / "runs" / "producer"
    runtime_root = audit_root / "alignment_runtime_01"
    audit_root.mkdir(parents=True)
    run_root.mkdir(parents=True)
    runtime_root.mkdir()
    claim_root = storage_root / "audits" / "gpu_claims"
    claim_root.mkdir(parents=True)
    producer_root = tmp_path / "producer-source"
    producer_root.mkdir()
    main_pid = 39001
    main_starttime = 456
    guard_pid = main_pid + 1 if wrong_guard_pid else main_pid
    guard_path = audit_root / "alignment_guard_01" / "receipt.json"
    guard = _guard_receipt(pid=guard_pid)
    _write_json(guard_path, guard)
    registration_path = audit_root / "alignment_registration_01.json"
    admission_path = audit_root / "alignment_admission_01.json"
    r6_path = audit_root / "source_equivalence_01.json"
    r6_document = {
        "state": "verified_runtime_source_equivalence", "previous_commit": leaf.R6_COMMIT,
        "current_commit": producer_commit,
        "files": {"train_align.py": {"r6_sha256": "e" * 64, "current_sha256": "e" * 64, "identical": True}},
    }
    if profile["guard_fix_exception"]:
        guard_fix = profile["guard_fix"]
        r6_document["files"] = {
            f"runtime_file_{index:03d}.py": {
                "r6_sha256": f"{index:064x}", "current_sha256": f"{index:064x}", "identical": True,
            }
            for index in range(207)
        }
        r6_document["current_source"] = str(producer_root)
        r6_document["purpose"] = leaf.RESTART_R6_PURPOSE
        r6_document["not_full_epoch_measurement_or_model_result"] = True
        prior_failure_path = storage_root / guard_fix["prior_failure"]
        _write_json(prior_failure_path, {"state": "verified_prior_alignment_failure"})
        guard_fix_path = audit_root / "guard_fix_source_verification_01.json"
        _write_json(guard_fix_path, {
            "state": guard_fix["receipt_state"],
            "producer_commit": profile["commit"],
            "parent_producer_commit": guard_fix["parent_commit"],
            "main_fix_commit": guard_fix["main_fix_commit"],
            "guard_file": leaf.GUARD_FIX_FILE,
            "before_sha256": guard_fix["before_sha256"],
            "after_sha256": guard_fix["after_sha256"],
            "semantic_change": guard_fix["semantic_change"],
            "root_validation": guard_fix["root_validation"],
            "forward_model_training_and_evaluation_source_changed": False,
            "no_prior_model_weights_reused": True,
            "prior_failure": (
                "wrong-prior-failure.json" if bad_guard_prior_failure else str(prior_failure_path)
            ),
        })
        r6_document["exceptions"] = list(profile["r6_exceptions"])
        if extra_restart_exception:
            r6_document["exceptions"].append("unreviewed guard exception")
        r6_document["guard_fix"] = {"path": str(guard_fix_path), "sha256": _hash(guard_fix_path)}
        guard_sha_name = (
            "RESTART_GUARD_FIX_SHA256" if producer_commit == leaf.RESTART_PRODUCER_COMMIT
            else "PIDFD_RESTART_GUARD_FIX_SHA256"
        )
        monkeypatch.setattr(leaf, guard_sha_name, _hash(guard_fix_path))
    else:
        r6_document["exceptions"] = list(leaf.ORIGINAL_R6_EXCEPTIONS)
        if old_guard_fix:
            r6_document["guard_fix"] = {"unexpected": True}
        elif not omit_old_guard_fix:
            r6_document["guard_fix"] = None
        if extra_old_exception:
            r6_document["exceptions"].append("unreviewed exception")
    _write_json(r6_path, r6_document)
    if profile["guard_fix_exception"]:
        r6_sha_name = (
            "RESTART_R6_EQUIVALENCE_SHA256" if producer_commit == leaf.RESTART_PRODUCER_COMMIT
            else "PIDFD_RESTART_R6_EQUIVALENCE_SHA256"
        )
        monkeypatch.setattr(leaf, r6_sha_name, _hash(r6_path))
    manifest_binding = {"path": str(run_root / "inputs_and_commands.json"), "sha256": "a" * 64}
    source_config = {"path": str(run_root / "source_params.yaml"), "sha256": "b" * 64}
    runtime_config = {"path": str(run_root / "runtime_params.yaml"), "sha256": "c" * 64}
    command = [sys.executable, str(producer_root / "train_align.py"), "--save_dir", str(run_root / "alignment42_topk256")]
    argv_sha = __import__("hashlib").sha256(
        json.dumps(command, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    registration = {
        "schema_version": "a33-protected-gpu-leaf-v1",
        "dispatch_id": "alignment_01",
        "source": {
            "root": str(producer_root), "commit": producer_commit,
            "r6_equivalence": {"path": str(r6_path), "sha256": _hash(r6_path)},
        },
        "runner": {
            "output_root": str(run_root), "manifest": manifest_binding, "source_config": source_config,
            "runtime_config": runtime_config, "runtime_root": str(runtime_root), "inputs": {},
        },
        "leaf": {"stage": "alignment42", "argv_sha256": argv_sha, "output_path": command[-1]},
        "gpu": {
            "index": 0, "uuid": "GPU-3a8a9017-988b-89b5-996c-9b353bb953f8",
            "min_free_mib": 20_000, "max_utilization": 100, "poll_seconds": 30,
            "hold_seconds": 120, "claim_root": str(claim_root),
        },
        "admission_receipt": str(admission_path),
    }
    _write_json(registration_path, registration)
    registration_sha = _hash(registration_path)
    launch_path = audit_root / "alignment_launch_01.json"
    _write_json(launch_path, {
        "state": "registered_not_dispatched", "stage": "alignment42",
        "registration": {"path": str(registration_path), "sha256": registration_sha},
        "source_commit": producer_commit,
    })
    launch_sha = _hash(launch_path)
    dispatch_path = audit_root / "alignment_dispatch_01.json"
    _write_json(dispatch_path, {
        "state": "requested_not_completion", "stage": "alignment42",
        "launch": {"path": str(launch_path), "sha256": launch_sha}, "pid": 39000, "starttime": 455,
    })
    admission = {
        "state": "exec_issued", "dispatch_id": "alignment_01", "stage": "alignment42",
        "source_commit": producer_commit, "manifest_sha256": manifest_binding["sha256"],
        "argv_sha256": argv_sha, "output_path": command[-1], "runtime_config": runtime_config,
        "source_config": source_config, "argv": command,
        "gpu": {
            "claim_fd": 3, "claim_fd_inheritable": True, "claim_path": str(
                Path(registration["gpu"]["claim_root"]) / "gpu0.lock"
            ),
            "index": 0, "memory_free_mib": 24_206, "utilization_gpu_pct": 0,
            "uuid": registration["gpu"]["uuid"],
        },
        "main_identity": {"pid": main_pid, "sid": main_pid, "starttime": main_starttime},
    }
    _write_json(admission_path, admission)
    admission_sha = _hash(admission_path)
    start_path = audit_root / "root_alignment_start_verification_01.json"
    _write_json(start_path, {
        "state": "verified_formal_alignment_entry_running", "admission_sha256": admission_sha,
        "identity": {"pid": main_pid, "starttime": main_starttime, "state": start_state},
        "argv": command,
        "runtime_config_sha256": runtime_config["sha256"],
        "selected_environment": {
            "CUDA_VISIBLE_DEVICES": registration["gpu"]["uuid"],
            "SPECEMBEDDING_CONFIG": runtime_config["path"],
            "SPECEMBEDDING_RUNTIME_ROOT": str(runtime_root),
            "SPECEMBEDDING_REQUIRE_CUDA": "1",
            "SPECEMBEDDING_EXPECTED_CUDA_DEVICE": "cuda:0",
            "SPECEMBEDDING_EXPECTED_CUDA_UUID": registration["gpu"]["uuid"],
        },
        "claim_fd_present": [3], "formal_epoch_completion_not_yet_audited": True,
        "selected_checkpoint_not_yet_audited": True,
    })
    terminal_path = audit_root / "alignment_terminal_01.json"
    if include_terminal:
        _write_json(terminal_path, {
            "state": terminal_state, "stage": "alignment42", "exit_code": terminal_exit_code,
            "guard_receipt": str(guard_path), "guard_receipt_sha256": _hash(guard_path),
            "formal_model_completion_audited": False,
        })
    proc_root = tmp_path / "proc"
    (proc_root / str(main_pid)).mkdir(parents=True)
    (proc_root / str(main_pid) / "stat").write_text(
        _proc_stat(state, pid=main_pid, starttime=main_starttime), encoding="ascii",
    )
    if dispatch_state is not None:
        (proc_root / "39000").mkdir()
        (proc_root / "39000" / "stat").write_text(
            _proc_stat(dispatch_state, pid=39000, starttime=455), encoding="ascii",
        )
    if wrong_guard_pid:
        (proc_root / str(guard_pid)).mkdir()
        (proc_root / str(guard_pid) / "stat").write_text(
            _proc_stat("Z", pid=guard_pid, starttime=main_starttime), encoding="ascii",
        )
    monkeypatch.setattr(leaf.socket, "gethostname", lambda: "a33-host")
    args = SimpleNamespace(
        registration=registration_path, registration_sha256=registration_sha,
        terminal_sha256=_hash(terminal_path) if include_terminal else "d" * 64,
        producer_source_commit=producer_commit,
    )
    return args, storage_root, proc_root, registration_path, terminal_path


def test_formal_terminal_chain_requires_terminal_guard_and_admitted_pid_exit(tmp_path, monkeypatch):
    args, storage_root, proc_root, _, _ = _completion_chain_fixture(tmp_path, monkeypatch)
    proof = leaf._verify_formal_terminal_chain(
        args, storage_root=storage_root, hostname="a33-host", proc_root=proc_root,
    )
    assert proof["terminal"]["state"] == "leaf_exited_pending_completion_audit"
    assert proof["main_process_inactive"]["visibility"] == "same_identity_zombie"

    active_args, active_storage, active_proc, _, _ = _completion_chain_fixture(
        tmp_path / "active", monkeypatch, state="S",
    )
    with pytest.raises(leaf.CompletionLeafError, match="still active"):
        leaf._verify_formal_terminal_chain(
            active_args, storage_root=active_storage, hostname="a33-host", proc_root=active_proc,
        )

    launcher_args, launcher_storage, launcher_proc, _, _ = _completion_chain_fixture(
        tmp_path / "active-launcher", monkeypatch, dispatch_state="S",
    )
    with pytest.raises(leaf.CompletionLeafError, match="A33 dispatch launcher PID/starttime is still active"):
        leaf._verify_formal_terminal_chain(
            launcher_args, storage_root=launcher_storage, hostname="a33-host", proc_root=launcher_proc,
        )

    missing_args, missing_storage, missing_proc, _, terminal_path = _completion_chain_fixture(
        tmp_path / "missing", monkeypatch, include_terminal=False,
    )
    assert not terminal_path.exists()
    with pytest.raises(leaf.CompletionLeafError, match="does not exist"):
        leaf._verify_formal_terminal_chain(
            missing_args, storage_root=missing_storage, hostname="a33-host", proc_root=missing_proc,
        )

    wrong_args, wrong_storage, wrong_proc, _, _ = _completion_chain_fixture(
        tmp_path / "wrong-pid", monkeypatch, wrong_guard_pid=True,
    )
    with pytest.raises(leaf.CompletionLeafError, match="differs from the admitted training PID"):
        leaf._verify_formal_terminal_chain(
            wrong_args, storage_root=wrong_storage, hostname="a33-host", proc_root=wrong_proc,
        )


def test_restart_producer_uses_child_audit_root_and_separate_guard_fix_proof(tmp_path, monkeypatch):
    args, storage_root, proc_root, registration_path, _ = _completion_chain_fixture(
        tmp_path, monkeypatch, producer_commit=leaf.RESTART_PRODUCER_COMMIT,
    )
    proof = leaf._verify_formal_terminal_chain(
        args, storage_root=storage_root, hostname="a33-host", proc_root=proc_root,
    )
    assert registration_path == storage_root / leaf.RESTART_AUDIT_DIRECTORY / "alignment_registration_01.json"
    assert proof["source_equivalence"]["guard_fix"]["document"]["prior_failure"] == str(
        storage_root / leaf.AUDIT_DIRECTORY / "root_alignment_failure_verification_01.json"
    )
    assert Path(proof["source_equivalence"]["guard_fix"]["path"]).is_file()

    malformed_args, malformed_storage, malformed_proc, _, _ = _completion_chain_fixture(
        tmp_path / "bad-prior-failure", monkeypatch,
        producer_commit=leaf.RESTART_PRODUCER_COMMIT, bad_guard_prior_failure=True,
    )
    with pytest.raises(leaf.CompletionLeafError, match="exact tested producer repair"):
        leaf._verify_formal_terminal_chain(
            malformed_args, storage_root=malformed_storage,
            hostname="a33-host", proc_root=malformed_proc,
        )


@pytest.mark.parametrize("start_state", ("R", "S", "D"))
def test_pidfd_restart_accepts_live_start_states_with_exact_proof(tmp_path, monkeypatch, start_state):
    args, storage_root, proc_root, registration_path, _ = _completion_chain_fixture(
        tmp_path, monkeypatch, producer_commit=leaf.PIDFD_RESTART_PRODUCER_COMMIT,
        start_state=start_state,
    )
    proof = leaf._verify_formal_terminal_chain(
        args, storage_root=storage_root, hostname="a33-host", proc_root=proc_root,
    )
    assert registration_path == (
        storage_root / leaf.PIDFD_RESTART_AUDIT_DIRECTORY / "alignment_registration_01.json"
    )
    assert proof["source_equivalence"]["guard_fix"]["document"]["producer_commit"] == (
        leaf.PIDFD_RESTART_PRODUCER_COMMIT
    )
    assert proof["start_verification"]["path"].endswith("root_alignment_start_verification_01.json")


def test_pidfd_restart_rejects_zombie_start_and_unreviewed_exception(tmp_path, monkeypatch):
    zombie_args, zombie_storage, zombie_proc, _, _ = _completion_chain_fixture(
        tmp_path / "zombie-start", monkeypatch,
        producer_commit=leaf.PIDFD_RESTART_PRODUCER_COMMIT, start_state="Z",
    )
    with pytest.raises(leaf.CompletionLeafError, match="does not bind the admitted live training PID"):
        leaf._verify_formal_terminal_chain(
            zombie_args, storage_root=zombie_storage, hostname="a33-host", proc_root=zombie_proc,
        )

    bad_args, bad_storage, bad_proc, _, _ = _completion_chain_fixture(
        tmp_path / "extra-exception", monkeypatch,
        producer_commit=leaf.PIDFD_RESTART_PRODUCER_COMMIT, extra_restart_exception=True,
    )
    with pytest.raises(leaf.CompletionLeafError, match="unexpected file count or exception scope"):
        leaf._verify_formal_terminal_chain(
            bad_args, storage_root=bad_storage, hostname="a33-host", proc_root=bad_proc,
        )


@pytest.mark.parametrize("producer_commit", (
    leaf.PRODUCER_COMMIT,
    leaf.RESTART_PRODUCER_COMMIT,
))
def test_historical_failed_run_terminal_remains_rejected(tmp_path, monkeypatch, producer_commit):
    args, storage_root, proc_root, _, _ = _completion_chain_fixture(
        tmp_path, monkeypatch, producer_commit=producer_commit,
        terminal_state="failed_no_retry", terminal_exit_code=1,
    )
    with pytest.raises(leaf.CompletionLeafError, match="GPU terminal receipt is missing, failed"):
        leaf._verify_formal_terminal_chain(
            args, storage_root=storage_root, hostname="a33-host", proc_root=proc_root,
        )


def test_original_r6_accepts_only_its_two_reviewed_exceptions(tmp_path, monkeypatch):
    args, storage_root, proc_root, _, _ = _completion_chain_fixture(tmp_path, monkeypatch)
    proof = leaf._verify_formal_terminal_chain(
        args, storage_root=storage_root, hostname="a33-host", proc_root=proc_root,
    )
    assert proof["source_equivalence"]["guard_fix"] is None

    omitted_args, omitted_storage, omitted_proc, _, _ = _completion_chain_fixture(
        tmp_path / "missing-guard-fix", monkeypatch, omit_old_guard_fix=True,
    )
    omitted_proof = leaf._verify_formal_terminal_chain(
        omitted_args, storage_root=omitted_storage, hostname="a33-host", proc_root=omitted_proc,
    )
    assert omitted_proof["source_equivalence"]["guard_fix"] is None

    for name, fixture_kwargs in (
        ("guard-fix", {"old_guard_fix": True}),
        ("extra-exception", {"extra_old_exception": True}),
    ):
        bad_args, bad_storage, bad_proc, _, _ = _completion_chain_fixture(
            tmp_path / name, monkeypatch, **fixture_kwargs,
        )
        with pytest.raises(leaf.CompletionLeafError, match="unexpected exceptions or a guard-fix binding"):
            leaf._verify_formal_terminal_chain(
                bad_args, storage_root=bad_storage, hostname="a33-host", proc_root=bad_proc,
            )

    with pytest.raises(leaf.CompletionLeafError, match="explicitly supported A33 source"):
        leaf._producer_profile("0" * 40)


def test_restart_guard_source_equivalence_binds_historical_git_blobs(tmp_path, monkeypatch):
    root = tmp_path / "producer"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Synthetic Test")
    _git(root, "config", "user.email", "synthetic@example.invalid")
    guard_path = root / leaf.GUARD_FIX_FILE
    guard_path.parent.mkdir(parents=True)
    guard_path.write_text("old ESRCH handling\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "base guard")
    r6_commit = _git(root, "rev-parse", "HEAD")
    old_sha = _hash(guard_path)
    guard_path.write_text("fixed ESRCH handling\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "guard repair")
    restart_commit = _git(root, "rev-parse", "HEAD")
    new_sha = _hash(guard_path)

    monkeypatch.setattr(leaf, "R6_COMMIT", r6_commit)
    monkeypatch.setattr(leaf, "PRODUCER_COMMIT", r6_commit)
    monkeypatch.setattr(leaf, "RESTART_PRODUCER_COMMIT", restart_commit)
    monkeypatch.setattr(leaf, "OLD_GUARD_SHA256", old_sha)
    monkeypatch.setattr(leaf, "RESTART_GUARD_SHA256", new_sha)
    proof = leaf._verify_restart_guard_git_binding(root, restart_commit)
    assert proof == {
        "r6_sha256": old_sha,
        "original_producer_sha256": old_sha,
        "restart_producer_sha256": new_sha,
    }

    monkeypatch.setattr(leaf, "RESTART_GUARD_SHA256", "f" * 64)
    with pytest.raises(leaf.CompletionLeafError, match="separately verified guard-only repair"):
        leaf._verify_restart_guard_git_binding(root, restart_commit)


def test_pidfd_restart_guard_binding_tracks_each_historical_blob(tmp_path, monkeypatch):
    root = tmp_path / "producer"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Synthetic Test")
    _git(root, "config", "user.email", "synthetic@example.invalid")
    guard_path = root / leaf.GUARD_FIX_FILE
    guard_path.parent.mkdir(parents=True)
    guard_path.write_text("R6 guard\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "R6 guard")
    r6_commit = _git(root, "rev-parse", "HEAD")
    old_sha = _hash(guard_path)
    _git(root, "commit", "--allow-empty", "-qm", "original producer")
    original_commit = _git(root, "rev-parse", "HEAD")
    guard_path.write_text("proc-race guard\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "proc-race repair")
    restart_commit = _git(root, "rev-parse", "HEAD")
    restart_sha = _hash(guard_path)
    guard_path.write_text("pidfd-race guard\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "pidfd-race repair")
    pidfd_commit = _git(root, "rev-parse", "HEAD")
    pidfd_sha = _hash(guard_path)

    monkeypatch.setattr(leaf, "R6_COMMIT", r6_commit)
    monkeypatch.setattr(leaf, "PRODUCER_COMMIT", original_commit)
    monkeypatch.setattr(leaf, "RESTART_PRODUCER_COMMIT", restart_commit)
    monkeypatch.setattr(leaf, "PIDFD_RESTART_PRODUCER_COMMIT", pidfd_commit)
    monkeypatch.setattr(leaf, "OLD_GUARD_SHA256", old_sha)
    monkeypatch.setattr(leaf, "RESTART_GUARD_SHA256", restart_sha)
    monkeypatch.setattr(leaf, "PIDFD_RESTART_GUARD_SHA256", pidfd_sha)
    proof = leaf._verify_restart_guard_git_binding(root, pidfd_commit)
    assert proof == {
        "r6_sha256": old_sha,
        "original_producer_sha256": old_sha,
        "parent_producer_sha256": restart_sha,
        "restart_producer_sha256": pidfd_sha,
    }

    monkeypatch.setattr(leaf, "PIDFD_RESTART_GUARD_SHA256", "f" * 64)
    with pytest.raises(leaf.CompletionLeafError, match="separately verified guard-only repair"):
        leaf._verify_restart_guard_git_binding(root, pidfd_commit)


def test_run_evidence_binds_registration_runtime_config_inputs_and_pending_runner_status(tmp_path, monkeypatch):
    producer_root = tmp_path / "producer"
    commit = _repo(producer_root, {"train_align.py": "training source\n"})
    monkeypatch.setattr(leaf, "PRODUCER_COMMIT", commit)
    run_root = tmp_path / "run"
    source_config = tmp_path / "params.yaml"
    source_config.write_text("source: true\n", encoding="utf-8")
    runtime_config = {
        "model": {"type": "graphormer"},
        "train": {"align": {"num_workers": 0}},
    }
    runtime_path = run_root / "runtime_params.yaml"
    runtime_path.parent.mkdir(parents=True)
    runtime_path.write_text(yaml.safe_dump(runtime_config), encoding="utf-8")
    input_path = tmp_path / "fixed-input.bin"
    input_path.write_bytes(b"synthetic input")
    command = [sys.executable, str(producer_root / "train_align.py"), "--save_dir", str(run_root / "alignment42_topk256")]
    manifest = {
        "git_commit": commit,
        "source_config": str(source_config),
        "source_config_sha256": _hash(source_config),
        "runtime_config": runtime_config,
        "candidate_graph_cache": {"enabled": True},
        "stages": [
            {"name": "import_v15"}, {"name": "import_validation"}, {"name": "baseline_validation"},
            {"name": "alignment42", "gpu": True, "command": command},
        ],
        "inputs": {"fixture": {"path": str(input_path), "sha256": _hash(input_path),
                                "bytes": input_path.stat().st_size}},
    }
    manifest_path = run_root / "inputs_and_commands.json"
    _write_json(manifest_path, manifest)
    status_path = run_root / "status.json"
    _write_json(status_path, {
        "state": "running", "error": None, "runtime_config_sha256": _hash(runtime_path),
        "stages": [
            {"name": "import_v15", "state": "complete"},
            {"name": "import_validation", "state": "complete"},
            {"name": "baseline_validation", "state": "complete"},
            {"name": "alignment42", "state": "running"},
        ],
    })
    source_binding = {"path": str(source_config), "sha256": _hash(source_config)}
    runtime_binding = {"path": str(runtime_path), "sha256": _hash(runtime_path)}
    manifest_binding = {"path": str(manifest_path), "sha256": _hash(manifest_path)}
    cpu_checks = {}
    for phase in leaf.CPU_CHECK_PHASES:
        path = run_root / "cpu_leaf_receipts" / f"{phase}.json"
        receipt = {"state": "complete", "phase": phase, "preflight": {"sha256": manifest_binding["sha256"]}}
        _write_json(path, receipt)
        cpu_checks[phase] = {"phase": phase, "sha256": _hash(path)}
    registration = {
        "source": {"root": str(producer_root), "commit": commit, "r6_equivalence": {}},
        "runner": {
            "output_root": str(run_root), "manifest": manifest_binding, "source_config": source_binding,
            "runtime_config": runtime_binding, "runtime_root": str(tmp_path / "runtime"),
            "inputs": manifest["inputs"],
        },
        "leaf": {
            "stage": "alignment42", "argv_sha256": __import__("hashlib").sha256(
                json.dumps(command, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest(), "output_path": command[-1],
        },
        "cpu_checks": cpu_checks,
    }
    monkeypatch.setenv("SPECEMBEDDING_CONFIG", str(runtime_path))
    args = SimpleNamespace(
        run_root=run_root, producer_source_root=producer_root, producer_source_commit=commit,
        manifest_sha256=_hash(manifest_path),
    )
    completion_chain = {"admission": {"argv": command}}

    proof = leaf._verify_run_evidence(args, registration, completion_chain)
    assert proof["source_config"]["sha256"] == _hash(source_config)
    assert proof["status"]["stages"] == ["import_v15", "import_validation", "baseline_validation", "alignment42"]
    assert proof["status"]["stage_states"] == ["complete", "complete", "complete", "running"]
    assert proof["inputs"][0]["path"] == str(input_path)

    status_path.write_text(json.dumps({
        "state": "complete", "error": None, "runtime_config_sha256": _hash(runtime_path),
        "stages": [{"name": name, "state": "complete"}
                   for name in ("import_v15", "import_validation", "baseline_validation", "alignment42")],
    }), encoding="utf-8")
    with pytest.raises(leaf.CompletionLeafError, match="remain in its registered alignment-complete-pending state"):
        leaf._verify_run_evidence(args, registration, completion_chain)

    status_path.write_text(json.dumps({
        "state": "failed", "error": "prior formal run failed",
        "runtime_config_sha256": _hash(runtime_path),
        "stages": [
            {"name": "import_v15", "state": "complete"},
            {"name": "import_validation", "state": "complete"},
            {"name": "baseline_validation", "state": "complete"},
            {"name": "alignment42", "state": "failed"},
        ],
    }), encoding="utf-8")
    with pytest.raises(leaf.CompletionLeafError, match="remain in its registered alignment-complete-pending state"):
        leaf._verify_run_evidence(args, registration, completion_chain)
