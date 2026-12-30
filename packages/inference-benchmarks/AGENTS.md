# inference-benchmarks agent instructions

- Read README.md and docs/specs/README.md before changing behavior.
- This repository owns its component. Never import lab or assume sibling checkouts.
- Preserve user work, source history, and extraction provenance.
- The v1 offline observation CLI and bounded local JSONL capture are executable. HTTP adapters remain planned.
- Declare dependencies explicitly. Do not install GPU stacks or contact providers implicitly.
- Keep datasets, weights, credentials, caches, and large run artifacts outside Git.
- Run focused checks for changed behavior and git diff --check; retain proof limits.
