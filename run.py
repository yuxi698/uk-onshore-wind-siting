"""Reproduce the UK wind study. Use --check to verify a completed run."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
# Source downloads and GIS preprocessing (00, 02) are separate from the public run.
STAGES = (1, 3, 4, *range(7, 26), *range(27, 30))
ARCHIVES = {
    "inputs.zip": (ROOT, "2e80da9c39220dea3250c1cbd3be01970e0d1ac506ded55c8c71aa23d509cd73"),
    "screening.zip": (OUTPUTS, "b934ea3bd5b8b247f767e70f3a765960b0340f90fb748e4a74f63c299a1ca7e8"),
}


def prepare_inputs():
    """Check both snapshots before extracting missing files. Preserve local experiments."""
    for name, (_, expected) in ARCHIVES.items():
        with (ROOT / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} differs from the published snapshot.")
    for name, (destination, _) in ARCHIVES.items():
        with zipfile.ZipFile(ROOT / name) as archive:
            for member in archive.namelist():
                if not (destination / member).is_file():
                    archive.extract(member, destination)


def stage_path(number):
    """Require a unique script so a backup file cannot change the calculation."""
    scripts = sorted(ROOT.glob(f"{number:02d}_*.py"))
    if len(scripts) != 1:
        raise RuntimeError(f"Expected one script for stage {number:02d}, found {len(scripts)}.")
    return scripts[0]


def run_stage(script, env, log_dir):
    start = time.monotonic()
    print("Running", script.name, flush=True)
    result = subprocess.run(
        [sys.executable, "-u", script.name],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf8",
        errors="replace",
    )
    log = result.stdout
    # Shorten the most specific paths first, including environments inside the home folder.
    for location, label in [
        (ROOT, "."),
        (Path(sys.prefix), "<environment>"),
        (Path.home(), "<user>"),
    ]:
        log = log.replace(str(location), label)
    log_path = log_dir / f"{script.stem}.txt"
    log_path.write_text(log, encoding="utf8")
    if result.returncode:
        raise RuntimeError(f"{script.name} failed. See {log_path.name}\n{log[-2200:]}")
    print(f"Completed in {time.monotonic() - start:.1f} seconds.", flush=True)


def run(first_stage):
    scripts = [stage_path(n) for n in STAGES if n >= first_stage]
    prepare_inputs()
    logs = OUTPUTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLCONFIGDIR=str(OUTPUTS / "cache" / "mpl"),
        NUMBA_CACHE_DIR=str(OUTPUTS / "cache" / "numba"),
    )
    for script in scripts:
        run_stage(script, env, logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Verify existing outputs without running stages"
    )
    mode.add_argument(
        "--from-step",
        type=int,
        default=1,
        choices=STAGES,
        help="Resume at a numbered analysis stage",
    )
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE") not in (None, "", "0"):
        parser.error("Validation requires Python assertions. Disable -O and PYTHONOPTIMIZE.")
    if not args.check:
        run(args.from_step)
    elif not (OUTPUTS / "recommended/portfolio.csv").exists():
        parser.error("No portfolio to verify. Run python run.py first.")
    from verify_run import check

    check(ROOT)


if __name__ == "__main__":
    main()
