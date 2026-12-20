"""Rebuild the paper's numeric macros from public summaries in a temporary directory."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STUDY = Path("eacl27/argmining")
ENTRY = re.compile(r"^\\expandafter\\def\\csname num@\\detokenize\{([^}]+)\}\\endcsname\{(.*)\}$")


def read_macros(path):
    definitions = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = ENTRY.fullmatch(line)
        if match:
            name, value = match.groups()
            if name in definitions:
                raise ValueError(f"{path.name} defines {name} twice")
            definitions[name] = value
    return definitions


def check_plans():
    record = (ROOT / STUDY / "plan_hashes.txt").read_text(encoding="utf-8")
    plans = [ROOT / STUDY / "plan.md", *sorted((ROOT / STUDY).glob("plan_part?.md"))]
    if len(plans) != 18:
        raise ValueError(f"Expected 18 plans, found {len(plans)}")
    for path in plans:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entry = rf"{digest}\s+(?:eacl27/argmining/)?{re.escape(path.name)}(?=[\s,]|$)"
        if not re.search(entry, record):
            raise ValueError(f"Plan digest absent from the registration log: {path.name}")
    print("All 18 plan digests match the local registration log.", flush=True)


def rebuild():
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work)
        site = stage / STUDY
        site.mkdir(parents=True)
        generator = site / "make_numbers.py"
        shutil.copyfile(ROOT / STUDY / generator.name, generator)
        results = stage / "results"
        shutil.copytree(ROOT / "results/summary", results / "summary")
        for table in ("screening.json", "ledger.json"):
            shutil.copyfile(ROOT / "results" / table, results / table)
        subprocess.run([sys.executable, "-I", str(generator)], cwd=stage, check=True)
        return read_macros(site / "numbers.tex")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", nargs="?", type=Path, default=ROOT.parent / "paper",
                        help="Directory holding main.tex and numbers.tex")
    paper = parser.parse_args().paper
    check_plans()
    used = set(re.findall(r"\\N\{([^}]+)\}", (paper / "main.tex").read_text(encoding="utf-8")))
    if not used:
        raise ValueError("No numeric references found in main.tex")
    supplied = read_macros(paper / "numbers.tex")
    expected = rebuild()
    errors = []
    for key in sorted(used):
        if key not in supplied or key not in expected or supplied[key] != expected[key]:
            errors.append(f"{key}: paper {supplied.get(key)!r}, summaries {expected.get(key)!r}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"All {len(used)} distinct numeric macros in main.tex match the aggregate release.")


if __name__ == "__main__":
    main()
