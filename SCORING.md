# L02 paired validation replay

The `scoring/` directory contains a source overlay for an existing compatible SpecEmbedding checkout. Use a fresh, isolated copy of the project with its original model, tokenizer, graph conversion and runtime dependencies. Copy the contents of `snapshots/v4/` into the copy, then the contents of `scoring/`. Verify the pinned file hashes, Python import locations, versions and test suite before use. Keep all local artifacts separate from these sources.

First follow [the candidate audit instructions](CANDIDATE_CONTEXT.md). Compare the ordered candidate digests and the per-query context digest across hosts. Retain the local v4 coverage summary, the recovered index and the locally bound context together.

The [entry point](scoring/analysis/run_structure_library_a12.py) documents the JSON configuration. Replace every placeholder with a verified local value. The encoder specification digest comes from the following command.

```sh
python -m analysis.run_structure_library_a12 --show-spec-sha256
```

Before inference, check the selected checkpoint and the archived validation reference using the frozen adapter. Measure representative graph batches, indexing, memory mapping, host memory, device memory, disk capacity and wall time on the execution host. Use the managed resource launcher for each stage. Select one explicit CUDA device for inference. Set output and scratch paths on external storage.

The commands below show the payload arguments for that launcher. Create the replay configuration only after verifying the bank manifest. It extends the build configuration with `fingerprints.vector_bank_manifest_sha256`.

```sh
python -m analysis.run_structure_library_a12 build-bank --config "$BUILD_CONFIG" --device "$CUDA_DEVICE"
python -m analysis.run_structure_library_a12 replay --config "$REPLAY_CONFIG" --device "$CUDA_DEVICE"
python -m analysis.run_structure_library_a12 verify --config "$REPLAY_CONFIG"
python -m analysis.run_structure_library_a12 report --config "$REPLAY_CONFIG" \
  --context-run "$CONTEXT_RUN" --expected-context-summary-sha256 "$CONTEXT_SUMMARY_SHA256" \
  --output-dir "$REPORT_DIR"
```

The library bank contains one normalized 512-dimensional float32 vector per retained source row. Official candidates use the original representative structures. Both arms use the same query and frozen encoder. Only the first 256 base-ranked entries may change position under the fixed mass correction. Misses stay in the full denominator.

Inspect the completion hashes, the two Markdown tables and the aggregate JSON. The principal contrast is the change in Top-1 after reranking in the library arm minus the corresponding change in the official arm. Report it both across all retained spectra and among spectra whose target enters both pools. For each denominator, report the mean over spectra and the equally weighted mean over targets, averaging each target's spectra first.
