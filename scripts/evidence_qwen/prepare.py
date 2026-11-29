"""Build disjoint book-stratified panels of complete Sherlock Holmes stories."""

import argparse
import hashlib
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

BOOKS = (
    ("adventures", "6c94b03802c2fb2059b7f1521665a601d640f77e"),
    ("memoirs", "c66ec0e4e37f65e71bab4600d496b77388bdbc51"),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--books", type=Path, nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", type=int, default=4096)
    ap.add_argument("--queries", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(args.runtime.resolve()))
    manifest = []
    for book, (label, rev) in zip(args.books, BOOKS, strict=True):
        # Read the pinned tree itself; a local edit has no effect on the corpus.
        names = subprocess.check_output(
            ["git", "-C", str(book), "ls-tree", "-r", "--name-only", rev, "src/epub/text"], text=True
        ).splitlines()
        paths = [Path(name) for name in names if name.endswith(".xhtml")]
        paths.sort(key=lambda p: hashlib.sha256(("qwen-shared-read-v1/" + p.stem).encode()).digest())
        count = 0
        for p in paths:
            blob = subprocess.check_output(["git", "-C", str(book), "show", f"{rev}:{p.as_posix()}"])
            root = ET.fromstring(blob)
            type_tag = "{http://www.idpf.org/2007/ops}type"
            if not any("se:short-story" in e.get(type_tag, "").split() for e in root.iter()):
                continue
            body = "\n\n".join(
                " ".join("".join(e.itertext()).split())
                for e in root.iter()
                if e.tag.split("}")[-1] == "p"
            )
            proc = subprocess.run(
                [
                    str(args.runtime.resolve() / "llama-tokenize"),
                    "-m",
                    str(args.model.resolve()),
                    "--ids",
                    "--no-bos",
                    "--no-parse-special",
                    "--no-escape",
                    "--stdin",
                    "--log-disable",
                ],
                input=body,
                text=True,
                capture_output=True,
                check=True,
                env=env,
            )
            tokens = np.asarray(json.loads(proc.stdout), dtype="<i4")
            length = args.prefix + args.queries
            if len(tokens) < length:
                continue
            # Start-of-story continuous prefix; titles, publishers' boilerplate, and chat wrapper omitted.
            seq = tokens[:length]
            key = label + "_" + p.stem
            tokpath = args.out / (key + ".i32")
            seq.tofile(tokpath)
            phase = "calibration" if count % 2 == 0 else "evaluation"
            manifest.append(
                dict(
                    key=key,
                    book=label,
                    story=p.name,
                    revision=rev,
                    split=phase,
                    full_story_tokens=len(tokens),
                    prefix=args.prefix,
                    queries=args.queries,
                    text_sha256=hashlib.sha256(body.encode()).hexdigest(),
                    tokens_sha256=hashlib.sha256(seq.tobytes()).hexdigest(),
                )
            )
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError(f"{book} has only {count} eligible stories")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(len(manifest), "distinct story documents")


if __name__ == "__main__":
    main()
