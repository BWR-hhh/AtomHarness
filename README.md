# AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots

[Paper (arXiv:2612.22959)](https://arxiv.org/abs/2612.22959) | [Project page](https://bwr-hhh.github.io/AtomHarness/)

Implementation of AtomHarness. AtomHarness splits a manipulation task into atomic actions and assigns each atom to a
scripted harness, a frozen VLA or an LLM agent.

<p align="center"><img src="assets/fig1_teaser.png" width="100%" alt="Left: an episode that the frozen VLA alone fails and AtomHarness solves. Right: success rate and LLM cost per episode on LIBERO-PRO."></p>

AtomHarness keeps the robustness of agentic robots at a fraction of their LLM cost. Left: on a LIBERO-PRO episode that
the frozen VLA alone fails, AtomHarness succeeds by assigning each atom to the harness (blue) or to the VLA (orange) and
verifying the goal (green). Right: on LIBERO-PRO, AtomHarness reaches a success rate comparable to the best agentic
system with 7x fewer LLM calls and 80x fewer input tokens.

| Benchmark | Status |
|---|---|
| LIBERO-PRO | released |
| RoboTwin 2.0 | coming soon |

## In action

Episodes that the frozen VLA alone fails and AtomHarness solves. In every clip, the left side is the frozen VLA alone
and the right side is AtomHarness.

**LIBERO-PRO.** "put the wine bottle in the bowl". Each atom is assigned to the harness or to the VLA, and the goal is
verified at the end. ([video](assets/ep_wine.mp4))

<p align="center"><img src="assets/ep_wine.gif" width="90%" alt="Left: the frozen VLA alone fails. Right: AtomHarness succeeds."></p>

**LIBERO-PRO.** "put the black bowl in the bottom drawer of the cabinet and close it". The harness moves to the bowl
and the VLA grasps it. No option is left for placing it in the drawer, so the LLM agent places it, and the harness
pushes the drawer closed. ([video](assets/ep_bowl.mp4))

<p align="center"><img src="assets/ep_bowl.gif" width="90%" alt="Left: the frozen VLA alone fails. Right: AtomHarness succeeds."></p>

**RoboTwin 2.0.** "... stack green block on red block, blue block on green block". The whole chain is scripted, with no
VLA or agent call. ([video](assets/ep_rt.mp4))

<p align="center"><img src="assets/ep_rt.gif" width="100%" alt="Left: the frozen VLA alone fails. Right: AtomHarness succeeds."></p>

Clips are sped up, by a different factor on each side. The side that ends first holds its last frame.

<p align="center"><img src="assets/fig3_qualitative.png" width="100%" alt="Three episodes shown as chains of atoms."></p>

Episodes as chains of atoms. The border color of a frame shows who executes the atom.

## Method

<p align="center"><img src="assets/fig2_overview.png" width="100%" alt="Overview of AtomHarness with the four stages Scan, Plan, Execute and Recover."></p>

Overview of AtomHarness. The LLM is called at two points only.

## Requirements

- Linux, one NVIDIA GPU with about 20 GB of memory (the VLA and SAM 3 services take about 9 GB each), 6 CPU cores and
  32 GB of RAM for six episodes in parallel.
- Python 3.10 to 3.12. Our runs used Python 3.11, PyTorch 2.7.1, MuJoCo 3.3.0 and robosuite 1.5.2. The full list of
  package versions of our environment is in `requirements-lock.txt`.
- Access to an OpenAI-compatible chat completions endpoint for the planner and the agent.

## Installation

```bash
pip install -e ".[libero-pro]"
```

```bash
liberopro-download-assets --skip-existing
```

The simulator, VLA and SAM 3 packages are those of the base framework (see `NOTICE`).

## Checkpoints

The VLA is the published Pi0.5 checkpoint `RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT`, used frozen.

```bash
hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT --local-dir ./checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT
```

SAM 3 (`facebook/sam3`), with `sam3.pt` placed at `./checkpoints/sam3/sam3.pt`:

```bash
modelscope download facebook/sam3 --local-dir ./checkpoints/sam3
```

## Configuration

```bash
cp .env.example .env
```

Fill in `OPENAI_BASE_URL` and `OPENAI_API_KEY`. The LLM is `gpt-6-astra` with low reasoning effort (the defaults of
`--model` and `--reasoning-effort` in `robots/libero/atomharness/run.py`). The VLA-alone baseline needs no LLM.

## LIBERO-PRO

One run is one configuration on one seed over the 80 LIBERO-PRO tasks (8 suites x 10 tasks). The seed selects the
initial state of every task (initial state index = seed % 50). The paper uses seeds 7 to 16 (`scripts/seeds.txt`),
which gives 800 episodes per configuration.

| Configuration | Meaning |
|---|---|
| `atomharness` | the full system |
| `no_agent` | without the LLM agent |
| `no_vla` | every atom is executed by the harness, the VLA is never asked |
| `vla_alone` | the frozen VLA end to end with the full task instruction |

One run (starts the two services on GPU 0, runs 80 episodes with six in parallel, stops the services):

```bash
bash scripts/run_eval.sh atomharness 7
```

All 800 episodes of one configuration:

```bash
for s in $(cat scripts/seeds.txt); do bash scripts/run_eval.sh atomharness $s; done
```

The summary table (success rate per suite and overall, LLM calls, tokens and time per episode):

```bash
python scripts/summarize.py runs
```

A run is resumable: starting it again skips every episode that already has a `result.json`.

One episode by hand, with the services already running on the default ports 8223 (VLA) and 8114 (SAM 3):

```bash
CONFIG=atomharness bash scripts/run_episode.sh libero_goal_swap 3 7 runs/demo
```

### Expected results

Success rate (%) over the 800 episodes, as reported in the paper. `-T` is the task perturbation and `-S` the position
(swap) perturbation of a suite.

| Configuration | Spat-T | Spat-S | Obj-T | Obj-S | Goal-T | Goal-S | L10-T | L10-S | Overall |
|---|---|---|---|---|---|---|---|---|---|
| `vla_alone` | 41.0 | 56.0 | 57.0 | 71.0 | 35.0 | 36.0 | 47.0 | 9.0 | 44.0 |
| `no_vla` | 94.0 | 89.0 | 100.0 | 100.0 | 79.0 | 70.0 | 64.0 | 69.0 | 83.1 |
| `no_agent` | 92.0 | 92.0 | 98.0 | 99.0 | 96.0 | 78.0 | 61.0 | 73.0 | 86.1 |
| `atomharness` | 97.0 | 98.0 | 100.0 | 99.0 | 99.0 | 86.0 | 79.0 | 78.0 | 92.0 |

For `atomharness`, the paper reports 3.4 LLM calls, 27.1k input tokens and 82 s per episode.

A run is not deterministic. The seed fixes the initial state of the objects, but the placement of the fixtures is
drawn anew in every run, and the VLA's sampling and the LLM's replies also vary. Numbers
of a new run therefore differ from the table by run-to-run variation.

In the paper, an episode whose LLM log contains a provider error was discarded and run again with the same code,
whatever its outcome. `llm.jsonl` and `agent_llm.jsonl` in the episode directory hold these logs.

## Output of an episode

`runs/<config>_s<seed>/<suite>/t<task>/` contains `result.json` (success in `terminated`, LLM usage, the plan, the
atoms and what executed them), `episode.mp4`, `llm.jsonl`, `receipts.jsonl` (one line per executed step) and the logs
of the simulator and of the run.

## Code map

| Path | Content |
|---|---|
| `robots/libero/atomharness/run.py` | entry point of one episode |
| `robots/libero/atomharness/perception.py`, `fixtures.py`, `registry.py` | scan: objects and fixtures from RGB-D and SAM 3 masks |
| `robots/libero/atomharness/planner.py`, `llm.py`, `prompts.py`, `goals.py` | planner: goal predicates over instance IDs, and their checks |
| `robots/libero/atomharness/chunks.py`, `methods.py`, `motion.py`, `geometry.py`, `skill.py` | atoms and who executes them (harness motion or VLA) |
| `robots/libero/atomharness/executor.py`, `recovery.py`, `contracts.py` | execution loop, atom-end checks and recovery |
| `robots/libero/atomharness/agent.py` | the LLM agent that takes over a failed atom |
| `robots/libero/atomharness/config.py`, `data/` | constants and statistics measured on the training demonstrations |
| `robots/libero/atomharness/sim_server.py` | simulator server |
| `baselines/vla_alone.py` | the VLA-alone baseline |
| `tools/serve_gpu.py` | starts the VLA and SAM 3 services |
| `rpent/`, `robots/libero/*.py` | RPC, service and environment code of the base framework |

## RoboTwin 2.0

Coming soon.

## Citation

```bibtex
@misc{atomharness2026,
  title  = {AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots},
  author = {Wenrui Bao and Anh Dao and Chetan Choudhary and Huanrui Yang and Di Wu and Yuzhang Shang},
  year   = {2026},
  eprint = {2612.22959},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url    = {https://arxiv.org/abs/2612.22959}
}
```

## License

Apache License 2.0, see `LICENSE` and `NOTICE`.
