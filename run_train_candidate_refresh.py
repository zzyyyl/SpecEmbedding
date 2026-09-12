"""Launch one fixed, audited D33 train-only GPU measurement child.

The CPU preflight receipt and fixed source are required explicitly.  This
entry only admits one child, records the process/output binding, and exits
nonzero for every incomplete or failed measurement.
"""

from SpecEmbedding.utils.train_candidate_refresh_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
