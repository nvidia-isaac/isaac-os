# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resumable curl transport; parent CMake verifies and publishes returned candidates."""

import argparse
from datetime import timezone
from email.utils import parsedate_to_datetime
import fcntl
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit


class RateLimitError(OSError):
    """Carry the server's retry delay without exposing response headers in logs."""

    def __init__(self, retry_after):
        super().__init__('The server rate limit was reached (HTTP 429).')
        self.retry_after = retry_after


def retry_after_seconds(headers):
    """Read Retry-After from the final response, not a redirect or proxy response."""
    value = ''
    for line in headers.split('\n'):
        if line.startswith('HTTP/'):
            value = ''
        else:
            name, _, content = line.partition(':')
            if name.lower() == 'retry-after':
                value = content.strip()
    if value.isascii() and value.isdecimal():
        # Very large values become infinity and exceed the retry wait budget.
        return float(value)
    try:
        deadline = parsedate_to_datetime(value)
        # The obsolete asctime HTTP-date has no timezone field, but denotes UTC.
        if deadline.tzinfo is None and re.fullmatch(
            r'(Mon|Tue|Wed|Thu|Fri|Sat|Sun) '
            r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) '
            r'([0-9]{2}| [0-9]) [0-9]{2}:[0-9]{2}:[0-9]{2} [0-9]{4}',
            value,
        ):
            deadline = deadline.replace(tzinfo=timezone.utc)
        if deadline.tzinfo is not None:
            return max(0, deadline.timestamp() - time.time())
    except (OverflowError, TypeError, ValueError):
        pass
    return None


def reset_partial(partial, metadata):
    """Invalidate metadata before removing bytes, including across crashes."""
    metadata.unlink(missing_ok=True)
    partial.unlink(missing_ok=True)


def load_partial_state(url, identity, partial, metadata):
    """Load resume metadata only when it belongs to the requested resource."""
    try:
        state = json.loads(metadata.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        state = {}
    if not isinstance(state, dict):
        state = {}
    if state.get('url') != url or state.get('identity') != identity:
        reset_partial(partial, metadata)
        state = {}
    return state


def save_partial_state(metadata, state):
    """Persist resume metadata atomically before writing response bytes."""
    temporary_metadata = Path(str(metadata) + '.new')
    with temporary_metadata.open('w', encoding='utf-8') as stream:
        json.dump(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_metadata, metadata)


def download_attempt(url, destination, identity, lock_fds):
    """Download into a partial file and return a stable candidate for parent verification."""
    partial = Path(str(destination) + '.part')
    metadata = Path(str(partial) + '.json')
    load_partial_state(url, identity, partial, metadata)
    offset = partial.stat().st_size if partial.exists() else 0
    save_partial_state(metadata, {'url': url, 'identity': identity})
    print(f'Downloading {destination.name}: continuing from {offset:,} bytes.', flush=True)
    token = os.environ.get('HF_TOKEN')
    parsed = urlsplit(url)
    auth_header = None
    if (
        token
        and parsed.scheme == 'https'
        and parsed.netloc.lower() in ('huggingface.co', 'huggingface.co:443')
    ):
        if '\r' in token or '\n' in token:
            raise ValueError('HF_TOKEN must not contain newline characters.')
        auth_header = f'Authorization: Bearer {token}\n'

    # Retry outside curl: its internal retries can discard bytes from a failed attempt.
    # Inherit the lock so an orphaned curl still excludes competing cache writers.
    result = subprocess.run(
        [
            'curl',
            '--disable',
            '--fail',
            '--location',
            '--globoff',
            '--continue-at',
            '-',
            '--output',
            str(partial),
            '--connect-timeout',
            '60',
            '--speed-limit',
            '1',
            '--speed-time',
            '60',
            '--proto',
            '=http,https',
            '--proto-redir',
            '=https' if auth_header else '=http,https',
            '--header',
            'Accept-Encoding: identity',
            '--dump-header',
            '-',
            '--write-out',
            '\n%{http_code}',
            *(['--header', '@-'] if auth_header else []),
            '--url',
            url,
        ],
        input=auth_header,  # Keep the token out of process arguments.
        stdout=subprocess.PIPE,
        text=True,
        encoding='iso-8859-1',  # HTTP headers need not be valid UTF-8.
        check=False,
        pass_fds=lock_fds,
    )
    headers, _, status = result.stdout.rpartition('\n')
    # HTTP 416 may mean the retained bytes are complete. Only parent CMake's
    # checksum check can decide; hand it a candidate even for rejected ranges.
    if result.returncode == 0 or status == '416':
        with partial.open('rb') as stream:
            os.fsync(stream.fileno())
        # Finish staging under the transport lock. Orphaned curl processes write
        # only .part files, never the candidate being verified by parent CMake.
        os.replace(partial, destination)
        metadata.unlink(missing_ok=True)
        return
    if result.returncode == 33:
        reset_partial(partial, metadata)
    if result.returncode == 22 and status == '429':
        raise RateLimitError(retry_after_seconds(headers))
    raise OSError(f'curl exited with code {result.returncode} (HTTP {status}).')


def download(url, destination, identity, attempts=3, retry_delay=5, *, lock_fds=()):
    """Retry resumable HTTP downloads without discarding retained partial bytes."""
    partial = Path(str(destination) + '.part')
    rate_limit_delay = 30
    waited = 0
    for attempt in range(1, attempts + 1):
        try:
            download_attempt(url, destination, identity, lock_fds)
            return
        except (OSError, ValueError) as error:
            print(
                f'Download attempt {attempt} of {attempts} failed: {error}',
                file=sys.stderr,
                flush=True,
            )
            rate_limited = isinstance(error, RateLimitError)
            delay = retry_delay
            if rate_limited:
                if error.retry_after is not None:
                    delay = max(rate_limit_delay, error.retry_after)
                else:
                    delay = min(120, rate_limit_delay + random.uniform(0, rate_limit_delay / 4))
                rate_limit_delay = min(120, rate_limit_delay * 2)
            # Bound retry waiting to ten minutes. Never shorten a server's delay
            # to fit the budget: stop and retain the partial file instead.
            over_budget = waited + delay > 600
            if attempt == attempts or over_budget:
                reason = ''
                if rate_limited:
                    reason = ' The server is still rate limiting requests (HTTP 429).'
                if over_budget:
                    reason += ' The required delay exceeds the remaining 600-second wait budget.'
                raise RuntimeError(
                    f'Unable to download {destination.name}.{reason} '
                    f'Any resumable bytes are retained at {partial}; '
                    + (
                        'wait for the server rate limit to clear, then rerun the same command.'
                        if rate_limited
                        else 'rerun the same command to retry.'
                    )
                ) from error
            if rate_limited:
                print(
                    f'Download of {destination.name} is rate limited (HTTP 429). '
                    f'Retrying in {delay:.1f} seconds.',
                    file=sys.stderr,
                    flush=True,
                )
            time.sleep(delay)
            waited += delay


def main():
    """Run a download under the transport lock and report actionable failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('destination', type=Path)
    parser.add_argument('identity')
    args = parser.parse_args()
    try:
        # Also protect transport writes if the CMake parent alone is killed.
        # The lock file must remain in place so all writers use the same inode.
        with Path(str(args.destination) + '.download.lock').open('a', encoding='utf-8') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not args.destination.exists():
                download(
                    args.url,
                    args.destination,
                    args.identity,
                    lock_fds=(lock.fileno(),),
                )
    except KeyboardInterrupt:
        print(
            'Download interrupted. Partial bytes are retained; rerun the same command to continue.',
            file=sys.stderr,
            flush=True,
        )
        return 130
    except RuntimeError as error:
        print(error, file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
