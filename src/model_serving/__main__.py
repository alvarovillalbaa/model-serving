"""Launch a portable CPU model on the calling process's stdin and stdout."""

import argparse
import os
from pathlib import Path
import stat
import sys

from .worker import LocalWorker, serve


def _read(path, limit):
    # A blocking open can wait for a FIFO writer before reaching the byte cap.
    nonblocking = getattr(os, "O_NONBLOCK", 0)
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | nonblocking)) as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("local artifact must be a regular file")
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("artifact exceeds its local size limit")
    return raw


def main(argv=None, *, worker_type=LocalWorker, backends=("cpu-reference", "cpu-kv"),
         description=__doc__, run=serve):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--backend", required=True, choices=backends)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--tokenizer-sha256", required=True)
    parser.add_argument("--max-requests", type=int, default=32)
    args = parser.parse_args(argv)
    try:
        import model_architectures as architecture
        import model_data as packing
        import model_tokenizers as tokenizers

        worker = worker_type(
            _read(args.model, 1024 * 1024), args.model_sha256,
            _read(args.tokenizer, 16384), args.tokenizer_sha256,
            architecture=architecture, tokenizers=tokenizers, packing=packing,
            max_requests=args.max_requests, backend=args.backend,
        )
        run(worker, sys.stdin.buffer, sys.stdout.buffer)
    except (OSError, ValueError, ImportError) as error:
        print(f"model-serving: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
