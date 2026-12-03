"""Compare this checkout with another ABC checkout: same scenes, physics and scores.

For each task and seed, a worker process per checkout builds the env, resets it,
holds ``init_q`` for 60 control steps (twice: through a fresh env and through one env
reset in place for every seed), and records hashes of the model and state and the
evaluator output. Any difference is printed and the exit code is 1.

    python -m abc_sim.fork_equivalence --reference-root /path/to/upstream/abc --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

_TASKS = (
    "inhand_transfer_item_to_other_side",
    "put_plastic_bottles_in_bin",
    "throw_plastic_bottles_in_bin",
    "grab_specific_object_from_clutter",
    "put_relative",
    "spell_cat",
    "count_into_opaque_box",
    "sort_lego_blocks",
    "sweep_away_paper_scraps_from_table",
    "set_up_chess_pieces_on_board",
    "sort_nuts_and_bolts",
    "conveyor_pick",
    "load_plates_into_dish_rack",
)
# Asset paths (and their offsets) depend on where the checkout lives.
_PATH_FIELDS = {"paths", "mesh_pathadr", "tex_pathadr", "hfield_pathadr"}


def _hash_model(model) -> str:
    import numpy as np

    h = hashlib.sha256()
    for name in sorted(dir(model)):
        if name.startswith("_") or name in _PATH_FIELDS:
            continue
        value = getattr(model, name, None)
        if isinstance(value, np.ndarray) and value.size:
            h.update(name.encode())
            h.update(np.ascontiguousarray(value).view(np.uint8).tobytes())
    return h.hexdigest()[:16]


def _episode(env, seed: int) -> dict:
    import numpy as np

    env.forget_arm_state()
    env.reset(seed=seed)
    record = {"model": _hash_model(env.model), "prompt": str(env.prompt)}
    action = env.get_init_q().astype(np.float32)
    for _ in range(60):
        env.step(action, render_obs=False)
    record["qpos"] = hashlib.sha256(np.asarray(env.data.qpos).tobytes()).hexdigest()[:16]
    result = env.evaluate_task()
    record["eval"] = (
        None if result is None else json.dumps(result.to_info(squeeze=True), default=str)
    )
    return record


def _worker(task: str, seeds: list[int]) -> dict:
    import abc_sim

    spec = abc_sim.get_task_spec(task)

    def make(seed: int):
        extra = {"seed": seed} if spec.env_task == "inhand_transfer" else {}
        return abc_sim.make_env(
            task=spec.env_task, prompt=spec.prompt, render_cameras=False, **extra
        )

    fresh = {}
    for seed in seeds:
        env = make(seed)
        fresh[str(seed)] = _episode(env, seed)
        env.close()
    env = make(seeds[0])
    reused = {str(seed): _episode(env, seed) for seed in seeds[::-1]}
    env.close()
    return {"fresh": fresh, "reused": reused}


def _run(root: Path, task: str, seeds: list[int]) -> dict:
    env = {**os.environ, "PYTHONPATH": f"{root}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    # Run this file against the other checkout's abc_sim (the reference need not contain it).
    argv = [__file__, "--worker", task, "--seeds", ",".join(map(str, seeds))]
    code = (
        f"import runpy, sys; sys.argv = {argv!r}; runpy.run_path({__file__!r}, run_name='__main__')"
    )
    cmd = [sys.executable, "-c", code]
    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=3600)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"{task} under {root} failed:\n{proc.stderr[-3000:]}")
    return json.loads(lines[-1])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--reference-root", type=Path, help="checkout to compare against")
    parser.add_argument("--tasks", default=",".join(_TASKS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.worker:
        print(json.dumps(_worker(args.worker, seeds)))
        return
    if args.reference_root is None:
        parser.error("--reference-root is required")
    here = Path(__file__).resolve().parents[1]
    failed = 0
    for task in args.tasks.split(","):
        ref = _run(args.reference_root.expanduser().resolve(), task, seeds)["fresh"]
        got = _run(here, task, seeds)
        diffs = [
            f"{mode} seed {seed} {key}"
            for mode in ("fresh", "reused")
            for seed, record in got[mode].items()
            for key, value in record.items()
            if ref[seed][key] != value
        ]
        print(
            f"task={task} seeds={len(seeds)} result={'identical' if not diffs else 'DIFFERENT'}",
            flush=True,
        )
        for line in diffs:
            print(f"  {line}")
        failed += bool(diffs)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
