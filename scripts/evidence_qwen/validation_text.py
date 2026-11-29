"""Write the two generated validation prompts for the native capture checker."""

import argparse
from pathlib import Path
from random import Random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    args.directory.joinpath("short.txt").write_text(
        "The red bag has four blue balls. Which color is the bag?\n", encoding="utf-8"
    )
    rng = Random(86731)
    colors = ["red", "blue", "green", "yellow", "pink", "violet"]
    rows = [
        f"Record {i:04}: {rng.choice(colors)}.\n"
        for i in rng.sample(range(1000, 9999), 680)
    ]
    args.directory.joinpath("long.txt").write_text(
        "Read the following ledger.\n"
        + "".join(rows)
        + "Identify the color in the last row.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
