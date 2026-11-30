#!/usr/bin/env python3
"""Fetch pinned arXiv sources locally; never overwrite modified source files.

The archives are not redistributed by this repository. Each archive's original
license remains in force. SHA-256 verification fails if upstream bytes change.
"""
from __future__ import annotations

from argparse import ArgumentParser
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent.parent

PAPERS: dict[str, dict[str, str]] = {
    "1606.02318": {
        "url": "https://arxiv.org/e-print/1606.02318",
        "sha256": "e0dd95f773a9340ebf3847e2d03407d619a45b85a581d1d22ab39f3326e40a50",
        "label": "Carleo & Troyer (2017)",
    },
    "1701.05039": {
        "url": "https://arxiv.org/e-print/1701.05039",
        "sha256": "8d56347687a5cb88153f3c808b2b2de20b2c6b812b63b753888c7f9310a831d6",
        "label": "Gao & Duan (2017)",
    },
    "1710.04045": {
        "url": "https://arxiv.org/e-print/1710.04045",
        "sha256": "2cb78e7909f8f69b77d68a2051bfecbc9013f1854649e5dad991b3fff8fc0b6e",
        "label": "Glasser, Pancotti, August, Rodriguez & Cirac (2018)",
    },
    "1802.09558": {
        "url": "https://arxiv.org/e-print/1802.09558",
        "sha256": "0c507723a706ef47b59ccc53a847d225f5ee39064b78e4fb77bbf2803ff2c468",
        "label": "Carleo, Nomura & Imada (2018)",
    },
    "1810.02352": {
        "url": "https://arxiv.org/e-print/1810.02352",
        "sha256": "109abbd24e0290767243216d888bbd9258dc0c166cf41576783e7559f07a61b8",
        "label": "Lu, Gao & Duan (2019)",
    },
    "2103.10293": {
        "url": "https://arxiv.org/e-print/2103.10293",
        "sha256": "e4404b1fbe1024617d8442ee3988e020e146dbf7ff30b8006599939c31c3e8c5",
        "label": "Sharir, Shashua & Carleo (2022)",
    },
}


def extract_members(data: bytes, expected_sha256: str) -> dict[str, bytes]:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"Source archive SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    members: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=BytesIO(data), mode="r:*") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    raise ValueError(f"Unsafe archive member path: {member.name}")
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"Unreadable member: {member.name}")
                members[member.name] = stream.read()
    except tarfile.ReadError:
        members["paper.tex"] = gzip.decompress(data)
    return members


def fetch_one(paper_id: str, dest_root: Path) -> None:
    meta = PAPERS[paper_id]
    destination = (dest_root / paper_id).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / "source.tar.gz"
    if archive_path.exists():
        data = archive_path.read_bytes()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            download = Path(tmp) / "source.tar.gz"
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "30",
                    "--max-time",
                    "180",
                    meta["url"],
                    "--output",
                    str(download),
                ],
                check=True,
            )
            data = download.read_bytes()
    members = extract_members(data, meta["sha256"])
    source = destination / "source"
    for name, content in members.items():
        path = source / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Locally modified source: {path}; refusing to overwrite")
    if not archive_path.exists():
        archive_path.write_bytes(data)
    for name, content in members.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print(f"Verified arXiv:{paper_id} ({meta['label']}) in {source}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "Papers")
    parser.add_argument("papers", nargs="*", default=list(PAPERS))
    args = parser.parse_args()
    for paper_id in args.papers:
        if paper_id not in PAPERS:
            raise SystemExit(f"Unknown paper id: {paper_id}")
        fetch_one(paper_id, args.destination)


if __name__ == "__main__":
    main()
