"""Summarize one complete FC0 series from JSONL on stdin."""
import json
import sys
from collections import Counter

from benchmarks.function_calling import CASES


def summarize(rows):
    expected = {(case, trial) for case in CASES for trial in range(1, 4)}
    if len(rows) != len(expected) or {(r['case'], r['trial']) for r in rows} != expected:
        raise ValueError('Expected exactly three trials per scenario')
    if len({r.get('variant', 'original') for r in rows}) != 1:
        raise ValueError('Mixed variants')
    passed = True
    for case in [*CASES, 'all']:
        attempts = [r for r in rows if case == 'all' or r['case'] == case]
        steps = [step for r in attempts for step in r['steps']]
        ok = sum(r['ok'] for r in attempts)
        if case != 'all':
            passed &= ok >= (3 if case == 'direct' else 2)
        errors = Counter(r['error'] for r in attempts if not r['ok'])
        usage = [s.get('usage') or {} for s in steps]
        counts = [sum(u[key] for u in usage) if all(key in u for u in usage) else 'N/A'
                  for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')]
        print(case, f'{ok}/{len(attempts)}', len(steps), *counts,
              round(sum(s['seconds'] for s in steps), 2), dict(errors))
    return passed


if __name__ == '__main__':
    print('case success requests input output total seconds errors')
    print('FC0', 'PASS' if summarize([json.loads(line) for line in sys.stdin]) else 'FAIL')
