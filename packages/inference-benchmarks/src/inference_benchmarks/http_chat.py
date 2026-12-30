"""Capture a closed-loop buffered chat workload on an explicit loopback port."""

import argparse
import asyncio
from hashlib import sha256
from pathlib import Path
import re
import sys
from time import perf_counter_ns

from .capture import _json, _loads
from .metrics import LEDGER_SCHEMA, summarize_ledger

SCHEMA = "inference-benchmarks.http-chat/v1"
_LIMIT = 16384


def _validate(plan):
    fields = {"schema", "target_id", "model", "port", "timeout_ms", "concurrency", "warmup", "requests"}
    if type(plan) is not dict or set(plan) != fields or plan["schema"] != SCHEMA:
        raise ValueError("invalid HTTP workload")
    for field in ("target_id", "model"):
        if type(plan[field]) is not str or not plan[field].strip() or len(plan[field]) > 128:
            raise ValueError("invalid target or model")
    for field, cap in (("port", 65535), ("timeout_ms", 10000), ("concurrency", 8)):
        if type(plan[field]) is not int or not 1 <= plan[field] <= cap:
            raise ValueError(f"invalid {field}")
    rows = plan["requests"]
    if (type(rows) is not list or not 1 <= len(rows) <= 128 or type(plan["warmup"]) is not int
            or not 0 <= plan["warmup"] < len(rows)):
        raise ValueError("expected 1 to 128 requests with at least one measured")
    ids = set()
    for row in rows:
        if (type(row) is not dict or set(row) != {"id", "messages", "max_tokens"}
                or type(row["id"]) is not str or not row["id"].strip() or len(row["id"]) > 128
                or row["id"] in ids or type(row["max_tokens"]) is not int
                or not 1 <= row["max_tokens"] <= 8192 or type(row["messages"]) is not list
                or not row["messages"] or len(_json(row)) > 8192):
            raise ValueError("invalid request, byte limit or duplicate ID")
        ids.add(row["id"])
        for message in row["messages"]:
            if (type(message) is not dict or set(message) != {"role", "content"}
                    or message["role"] not in ("system", "user", "assistant")
                    or type(message["content"]) is not str):
                raise ValueError("invalid message")
        if len(_json(_body(plan, row))) > 8192:
            raise ValueError("HTTP body exceeds byte limit")


def _body(plan, row):
    return {"model": plan["model"], "messages": row["messages"], "max_tokens": row["max_tokens"],
            "stream": False, "temperature": 0}


async def _exchange(port, payload, evidence):
    reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=_LIMIT)
    try:
        headers = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                   f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                   "Connection: close\r\n\r\n")
        writer.write(headers.encode() + payload)
        await writer.drain()
        head = await reader.readuntil(b"\r\n\r\n")
        status, *lines = head[:-4].split(b"\r\n")
        match = re.fullmatch(rb"HTTP/1\.[01] ([1-5][0-9]{2})(?: .*)?", status)
        if not match:
            raise ValueError("invalid response status")
        evidence["status"] = int(match[1])
        lengths = []
        for line in lines:
            key, sep, value = line.partition(b":")
            if not sep or key.strip().lower() in (b"transfer-encoding", b"content-encoding"):
                raise ValueError("unsupported response framing")
            if key.lower() == b"content-length":
                lengths.append(value.strip())
        if len(lengths) != 1 or not lengths[0].isdigit() or int(lengths[0]) > _LIMIT:
            raise ValueError("expected one bounded content length")
        raw = await reader.readexactly(int(lengths[0]))
        evidence["response_sha256"] = sha256(raw).hexdigest()
        response = _loads(raw)
        _json(response)  # reject overflowed JSON numbers before saving any decoded fields
        evidence["response"] = response
    finally:
        writer.close()


def _count(record):
    data = record["response"]
    if record["status"] != 200:
        raise ValueError("HTTP error")
    if (type(data) is not dict or data.get("model") != record["request"]["model"]
            or data.get("object") != "chat.completion" or type(data.get("choices")) is not list
            or len(data["choices"]) != 1 or type(data["choices"][0]) is not dict):
        raise ValueError("wrong completion identity or shape")
    choice = data["choices"][0]
    message, usage = choice.get("message"), data.get("usage")
    if (type(message) is not dict or message.get("role") != "assistant"
            or type(message.get("content")) is not str or choice.get("finish_reason") not in ("stop", "length")
            or type(usage) is not dict or any(type(usage.get(k)) is not int or usage[k] < 0
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
            or usage["completion_tokens"] > record["request"]["max_tokens"]
            or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]):
        raise ValueError("invalid completion or usage")
    return usage["completion_tokens"]


async def capture(plan):
    """Run warmup to completion, then measure waves with at most concurrency requests."""
    plan = _loads(_json(plan))
    _validate(plan)
    observations, exchanges = [], []

    async def one(row, phase, offered):
        record = {"request_id": row["id"], "request": _body(plan, row)}
        started = perf_counter_ns()
        tokens, outcome = None, "error"
        try:
            async with asyncio.timeout(plan["timeout_ms"] / 1000):
                await _exchange(plan["port"], _json(record["request"]), record)
                tokens = _count(record)
                outcome = "success"
        except TimeoutError:
            outcome = "timeout"
        except (ValueError, OSError, asyncio.LimitOverrunError, asyncio.IncompleteReadError) as error:
            record["error"] = type(error).__name__
            if isinstance(error, ValueError):
                record["reason"] = str(error)[:160]
        finished = perf_counter_ns()
        if finished - started >= plan["timeout_ms"] * 1_000_000:
            tokens, outcome = None, "timeout"
        return ({"request_id": row["id"], "phase": phase, "outcome": outcome,
                 "offered_ns": offered, "started_ns": started, "finished_ns": finished,
                 "first_token_ns": None, "output_tokens": tokens}, record)

    rows, width, n = plan["requests"], plan["concurrency"], plan["warmup"]
    for phase, group in (("warmup", rows[:n]), ("measurement", rows[n:])):
        start = perf_counter_ns()
        for offset in range(0, len(group), width):
            offered = perf_counter_ns()
            wave = group[offset:offset + width]
            for observation, record in await asyncio.gather(*(one(row, phase, offered) for row in wave)):
                observations.append(observation)
                exchanges.append(record)
    protocol = {k: v for k, v in plan.items() if k not in ("port", "target_id", "model")}
    ledger = {"schema": LEDGER_SCHEMA, "requests": observations, "target_id": plan["target_id"],
              "workload_id": sha256(_json(protocol)).hexdigest(), "token_count_rule": "usage.completion_tokens",
              "window": {"start_ns": start, "end_ns": perf_counter_ns()}}
    return {"schema": "inference-benchmarks.http-capture/v1", "plan": plan, "exchanges": exchanges,
            "ledger": ledger, "summary": summarize_ledger(ledger)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    args = parser.parse_args()
    try:
        with args.workload.open("rb") as stream:
            raw = stream.read(2**21 + 1)
        if len(raw) > 2**21:
            raise ValueError("workload exceeds 2 MiB")
        result = asyncio.run(capture(_loads(raw)))
        sys.stdout.buffer.write(_json(result))
        return int(any(row["outcome"] != "success" for row in result["ledger"]["requests"]))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
