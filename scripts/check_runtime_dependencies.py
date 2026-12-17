"""Check direct runtime packages in the selected environment without loading weights."""
import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("backend", "vision"))
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "requirements" / f"{args.profile}.txt"
    expected = ["torch==2.5.1+cu121", "torchvision==0.20.1+cu121"]
    expected.extend(
        line.strip() for line in manifest.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    failures = []
    for requirement in expected:
        name, pin = requirement.split("==", 1)
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "missing"
        if installed != pin:
            failures.append(f"{name}: expected {pin}, found {installed}")
    for failure in failures:
        print(failure)
    if not failures:
        print(f"{args.profile}: {len(expected)} direct packages match")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
