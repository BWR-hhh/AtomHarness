#!/usr/bin/env python3
"""Success rates and LLM cost of finished runs.

  python scripts/summarize.py [runs]

Reads runs/<config>_s<seed>/<suite>/t<k>/result.json (the layout of scripts/run_sweep.sh) and prints, per configuration,
the success rate per suite and overall, and the mean LLM calls / tokens / time per episode (planner plus agent). An episode counts as a success
when its result.json has "terminated": true (the benchmark's own success signal; for the VLA-alone baseline: within the
standard step limit of its suite family). Episodes without result.json are listed as missing and are not counted.
"""
import collections
import json
import pathlib
import re
import sys

SUITES = ["spatial_task", "spatial_swap", "object_task", "object_swap", "goal_task", "goal_swap", "10_task", "10_swap"]


def main() -> int:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    runs = collections.defaultdict(list)
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        m = re.fullmatch(r"(.+)_s(\d+)", d.name)
        if d.is_dir() and m:
            runs[m.group(1)].append((int(m.group(2)), d))
    if not runs:
        print(f"no <config>_s<seed> directories under {root}")
        return 1
    for config, seeds in runs.items():
        ok = collections.Counter(); n = collections.Counter(); missing = []; errors = []
        cost = collections.defaultdict(float)
        for seed, d in sorted(seeds):
            for suite in SUITES:
                for t in range(10):
                    p = d / suite / f"t{t}" / "result.json"
                    if not p.is_file():
                        missing.append(f"s{seed}/{suite}/t{t}")
                        continue
                    r = json.loads(p.read_text())
                    n[suite] += 1
                    ok[suite] += bool(r.get("terminated"))
                    if r.get("error"):
                        errors.append(f"s{seed}/{suite}/t{t}: {str(r['error'])[:80]}")
                    agent = ((r.get("agent") or {}).get("llm") or {})    # the agent's calls are counted separately
                    for k in ("llm_calls", "input_tokens", "cached_tokens", "output_tokens", "llm_secs"):
                        cost[k] += float(r.get(k) or 0) + float(agent.get(k) or 0)
                    cost["wall_s"] += float(r.get("wall_s") or 0)
        total = sum(n.values())
        print(f"\n== {config}: seeds {sorted(s for s, _ in seeds)}, {total} episodes")
        if not total:
            continue
        for suite in SUITES:
            if n[suite]:
                print(f"  {suite:13s} {ok[suite]:4d}/{n[suite]:<4d} {100 * ok[suite] / n[suite]:5.1f}%")
        print(f"  {'overall':13s} {sum(ok.values()):4d}/{total:<4d} {100 * sum(ok.values()) / total:5.1f}%")
        print("  per episode: " + ", ".join(f"{k} {cost[k] / total:.1f}" for k in
                                             ("llm_calls", "input_tokens", "cached_tokens", "output_tokens", "llm_secs", "wall_s")))
        if missing:
            print(f"  missing ({len(missing)}): {' '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
        if errors:
            print(f"  result.json with an error field ({len(errors)}):")
            for e in errors[:10]:
                print("    " + e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
