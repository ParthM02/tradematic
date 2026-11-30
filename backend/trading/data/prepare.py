"""Build a reusable causal feature panel from the local exports."""

import argparse
import json
from pathlib import Path

from backend.trading.data.minute import DEFAULT_DATA, read_minutes
from backend.trading.features.panel import build_panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = read_minutes(args.data)
    panel = build_panel(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    panel.save(args.output)
    audit = json.dumps(source.audit, indent=2)
    args.output.with_suffix(".audit.json").write_text(audit + "\n")
    print(audit)


if __name__ == "__main__":
    main()
