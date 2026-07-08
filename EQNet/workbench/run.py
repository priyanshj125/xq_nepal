from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve_script(name: str) -> Path:
    if name == "build-npy":
        path = ROOT / "build_foconet_npy_v2.py"
        if path.exists():
            return path
        raise FileNotFoundError("Missing required script: build_foconet_npy_v2.py")
    path = ROOT / f"{name}.py"
    if path.exists():
        return path
    raise FileNotFoundError(f"Script not found for: {name}")


TASKS = {
    "build-input": ["build_foconet_input"],
    "sp-ratios": ["compute_sp_ratios"],
    "build-npy": ["build-npy"],
    "predict": ["predict"],
    "train": ["train"],
    "api": ["app"],
    "full-build": ["build_foconet_input", "compute_sp_ratios", "build-npy"],
}


def run_script(script_name: str, extra_args: list[str]) -> int:
    script_path = resolve_script(script_name)
    command = [sys.executable, str(script_path), *extra_args]
    print(f"\n> {' '.join(command)}\n")
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Single place runner for EQNet workflows.")
    parser.add_argument(
        "task",
        choices=TASKS,
        help="Task to run from one folder.",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed to the underlying script.",
    )
    parsed = parser.parse_args()

    extra_args = parsed.args[1:] if parsed.args[:1] == ["--"] else parsed.args
    for script_name in TASKS[parsed.task]:
        code = run_script(script_name, extra_args if len(TASKS[parsed.task]) == 1 else [])
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
