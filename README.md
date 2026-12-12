# L02 candidate coverage source snapshots

This branch carries the fixed implementation used to build the comparison inputs. The manifest records per-file SHA-256 digests, candidate identity and ordering rules, and the original argument lists with runtime paths replaced by placeholders.

1. Run the coverage entry point from the v2 snapshot to generate the initial SQLite index. Retain the index and its failure receipt if the known unresolved source rows prevent publication.
2. Audit the unresolved rows against the pinned public source and that index. The diagnostic runs with the v4 snapshot on the Python module search path.
3. Run the coverage entry point from the v4 snapshot. Bind the new index and diagnostic output to the recovery arguments using their locally calculated SHA-256 digests.

Use the appropriate stage's pinned snapshot as the working directory. Set resource limits for the execution host before any full data preparation. The v4 synthetic tests can be run from its snapshot with Python unittest discovery and RDKit, NumPy and pandas installed.

Run the diagnostic from `snapshots/v4` so its imports resolve to the frozen code.

```sh
PYTHONPATH="$PWD" python ../../diagnose_unresolved.py \
  --source-tsv "$PUBCHEM_TSV" --stage-index "$V2_SQLITE" \
  --expected-stage-index-sha256 "$V2_SQLITE_SHA256" --output-json "$UNRESOLVED_JSON"
```
