"""Read a UTF-8 JSON observation ledger and emit its digest-bound summary."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import summarize_ledger


def _unique_object(pairs):
    record = {}
    for field, value in pairs:
        if field in record:
            raise ValueError("ledger contains a duplicate JSON field")
        record[field] = value
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path, help="path to one observation ledger")
    args = parser.parse_args(argv)
    try:
        raw = args.ledger.read_bytes()
        ledger = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        report = summarize_ledger(ledger)
    except (OSError, ValueError, RecursionError) as error:
        print(f"inference-benchmarks: {error}", file=sys.stderr)
        return 1
    report["ledger_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
