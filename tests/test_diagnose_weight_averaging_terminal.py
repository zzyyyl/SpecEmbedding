import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import diagnose_weight_averaging_terminal as terminal
from SpecEmbedding.utils.weight_averaging import (
    EpochWeightAverager,
    audit_weight_averaging,
    parameter_names_sha256,
)


def _weight_averaging_run(tmp_path: Path, epochs: int = 2):
    output = tmp_path / "alignment42_topk256"
    output.mkdir()
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(0.0)
        model.bias.fill_(0.0)
    averager = EpochWeightAverager(model, output, "stage2")
    for epoch in range(1, epochs + 1):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
            model.bias.fill_(float(epoch))
        averager.capture(epoch)

    validation_root = output / "validation_retrieval"
    validation_root.mkdir()
    history = {}
    for epoch in range(1, epochs + 1):
        artifact = f"validation_retrieval/stage2_epoch{epoch:03d}.pt"
        (output / artifact).write_bytes(b"synthetic validation payload")
        history[epoch] = {
            "epoch": epoch,
            "mean_validation_artifact": artifact,
            "validation_artifact": artifact,
        }
    weight_root = output / "weight_averaging" / "stage2"
    audit = audit_weight_averaging(
        weight_root, expected_epochs=epochs,
        expected_parameter_names=[name for name, _ in model.named_parameters()],
    )
    (output / "alignment_selection.json").write_text("{}\n", encoding="utf-8")
    initialization = {
        "parameter_names": [name for name, _ in model.named_parameters()],
        "parameter_names_sha256": parameter_names_sha256(
            [name for name, _ in model.named_parameters()]
        ),
    }
    (output / "initialization_receipt.json").write_text(
        json.dumps(initialization) + "\n", encoding="utf-8"
    )
    return output, history, audit


def test_terminal_consumer_reads_full_producer_receipt_schema(tmp_path):
    output, history, audit = _weight_averaging_run(tmp_path)

    # The public audit report is intentionally compact and omits these fields.
    assert "source_student_state_sha256" not in audit["records"][-1]
    assert "mean_artifact" not in audit["records"][-1]

    records = terminal._load_terminal_weight_records(output, [1, 2], history, audit)

    receipt = json.loads(
        (output / "weight_averaging" / "stage2" / "epoch002.json").read_text(encoding="utf-8")
    )
    assert records[2]["source_student_state_sha256"][-1] == receipt["student_state_tensor_sha256"]
    assert records[2]["mean_artifact"] == "mean_epoch002.pth"


def test_no_execute_rejects_missing_terminal_history_schema_before_gpu(tmp_path, monkeypatch):
    output, history, _ = _weight_averaging_run(tmp_path)
    history[2].pop("mean_validation_artifact")
    stage = {"stop_epoch": 2, "retrieval_history": list(history.values())}
    selection = {"validation_index": {"path": "synthetic", "sha256": "a" * 64}}
    monkeypatch.setattr(terminal, "_read_selection", lambda _output: (selection, stage, [1, 2]))

    args = SimpleNamespace(
        diagnostic_output=tmp_path / "diagnostic",
        output=output,
        execute=False,
    )
    with pytest.raises(ValueError, match="mean_validation_artifact"):
        terminal.run_diagnostic(args)
    assert not args.diagnostic_output.exists()
