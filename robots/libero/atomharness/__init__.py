"""AtomHarness on LIBERO-PRO: the execution layer.

The planner names instance IDs and goal predicates once from the scan; the harness normalizes them into goal atoms,
verifies every atom by perception (unknown is never success), and executes each step as a chain of short pieces, each run
by a harness primitive or by the frozen VLA; with --agent-takeover an LLM agent takes over a step that ran out of methods.
"""
