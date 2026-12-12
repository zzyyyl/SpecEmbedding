# Reproducing the candidate comparison

Start with a fresh checkout of this branch. Keep the v2 and v4 builds separate. Use the v4 output produced on the execution host, including its original SQLite index and recovery receipts. The earlier build instructions are in [README.md](README.md).

From `snapshots/v4`, run the following command under the host's resource guard. The output directory must be new. The expected digests identify the completed local v4 summary and the original versioned spectra file.

```sh
python -m analysis.audit_structure_library_context \
  --coverage-run "$COVERAGE_RUN" \
  --expected-summary-sha256 "$COVERAGE_SHA256" \
  --raw-validation-tsv "$SPECTRA_TSV" \
  --expected-raw-validation-sha256 "$SPECTRA_SHA256" \
  --output-dir "$CONTEXT_RUN"
```

Verify the local input bindings and the completed summary first. For cross-host comparison, check both ordered candidate fingerprints, the candidate context JSONL digest and the aggregate counts. A host-specific build ID, absolute input paths or SQLite storage layout can change file digests independently of the candidate identities. Keep the row-level artifacts on the execution host.

Every retained query contributes to the coverage denominator. Within each candidate pool the first eligible source entry represents a two-dimensional identity. The same-formula count excludes the target identity. It is computed for analysis after candidate selection and is never used to rank or add candidates.

The audit uses a single CPU process and allocates a two-byte formula code per source row plus bounded caches. Recheck the host budget before a full run.
