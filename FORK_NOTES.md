# Fork notes

This fork of [amazon-far/abc](https://github.com/amazon-far/abc) branches from
upstream `d0832d1` and carries small changes to `abc_sim/` that make simulator
episodes cheaper to build and run when many of them run in one machine (for
example multi-turn RL rollouts in worker processes). Nothing outside `abc_sim/`
changes. Every change keeps scenes, physics, evaluator results and rendered
pixels identical to upstream by default; options that trade memory or time are
off unless requested.

## Changes

| Commit | Change | Why | Measured effect |
| --- | --- | --- | --- |
| `db81fdc` | `MuJoCoYAMEnv.advance_physics` steps with one `mj_step(nstep=)` call when no task runtime is attached | The 17-step control loop called `mj_step` from Python once per physics step | 3-6 % less time per control step on light scenes (inhand_transfer 1565 to 1471 us, bottles 1586 to 1534 us); bit-identical states |
| `d8ad5c6` | `make_env(task="inhand_transfer")` passes its scene to the constructor (`MuJoCoYAMEnv(scene_xml_string=)`) | The constructor compiled the default bottles scene, which `reload_from_xml` then replaced | One compile less per `make_env`: 0.75 to 0.58 s |
| `7f4cc7a` | `make_env(scene_model_cache_size=)` sets the compiled-scene cache of the put_bottles and chess randomizers; `0` skips the copy | Each cached scene is a deep `MjModel` copy (0.1-0.3 GB); scale-randomized put_bottles scenes rarely repeat, so a 12-entry cache mostly holds dead copies | put_bottles env reset in place over 15 seeds: RSS plateau 4.8-5.5 GB with the default 12, 2.3-2.9 GB with 2, 2.0-2.4 GB with 0; a repeated seed still hits a 2-entry cache (0.06 s reset instead of 0.12 s) |
| `1bf0155` | `PutRelativeRandomizer.prepare_env` lays out its construction-time scene with seed 0 | The layout was sampled with an unseeded generator, and the sampler raises when it finds no non-overlapping placement, so `make_env` failed at random (once in about 30 constructions here) | `make_env(task="put_relative")` no longer fails; every reset still replaces the layout with its own seed's |
| this commit | `abc_sim/fork_equivalence.py`, this file | Check the fork against upstream | |

The default for `scene_model_cache_size` is `None`, which keeps the upstream
cache sizes (12 and 8).

## Checking equivalence

`abc_sim/fork_equivalence.py` builds, resets and steps every surveyed task in
this checkout and in a reference checkout, each in its own process, and
compares hashes of the compiled model (asset paths excluded), the state after
60 held control steps, the prompt and the evaluator output. It also runs the
seeds in reverse order through one env reset in place, to check that a reused
env gives the same episodes as a fresh one.

```bash
git clone https://github.com/amazon-far/abc.git /tmp/abc-upstream
git -C /tmp/abc-upstream checkout d0832d1
ln -s "$PWD/abc_sim/models/assets" /tmp/abc-upstream/abc_sim/models/assets   # reuse installed assets
python -m abc_sim.fork_equivalence --reference-root /tmp/abc-upstream --seeds 0,1,2
```

Expect one `task=... result=identical` line per task and exit code 0. A symlinked
asset directory is fine for this check but not for timing: randomizers resolve asset
paths through the link, so the rebuilt scene names different files than the first
compile and misses MuJoCo's in-process asset cache (about +0.25 s on the first reset
of a process here). Benchmark with real asset directories. On a
32-vCPU CPU machine (MuJoCo 3.8.1) all 13 tasks were identical for seeds 0-2,
fresh and reused.

## Measurements

Measured on a GCP n4-standard-32 (32 vCPU, 128 GB, no GPU), MuJoCo 3.8.1,
Python 3.12. The scripts and the full tables (memory, reset time, physics
steps per second and render time per task, before and after) live with the
code that drives this fork, in `abc-halo/benchmarks/` and `docs/abc_perf.md`
of the White Circle Halo workspace.
