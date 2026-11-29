"""Fetch one pinned official Docker Model Runner GGUF using the public OCI API."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

MODELS = {
    "smollm2": (
        "ai/smollm2",
        "d2df8c8349673b742670a837d1ee3a9c56d623ead32fea7e75ab9f6dcbfc2662",
        "ed5fa30c487b282ec156c29062f1222e5c20875a944ac98289dbd242e947f747",
    ),
    "qwen3": (
        "ai/qwen3",
        "18e5114fc13b1abd44b7fa36e24c951ab31c66d4aeccf3f6836a97f99f339923",
        "ebfd42b196c529c3b692c549585e62cc6e817b5a5aff8375b3724cdfbafa651a",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo, manifest_digest, weight_digest = MODELS[args.model]
    token_url = "https://auth.docker.io/token?" + urlencode({
        "service": "registry.docker.io", "scope": f"repository:{repo}:pull",
    })
    with urlopen(token_url, timeout=30) as reply:
        token = json.load(reply)["token"]
    base = f"https://registry-1.docker.io/v2/{repo}/"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.oci.image.manifest.v1+json"}
    manifest_request = Request(f"{base}manifests/sha256:{manifest_digest}", headers=headers)
    with urlopen(manifest_request, timeout=30) as reply:
        manifest_bytes = reply.read()
    if hashlib.sha256(manifest_bytes).hexdigest() != manifest_digest:
        raise ValueError("manifest digest mismatch")
    layer = next(layer for layer in json.loads(manifest_bytes)["layers"] if "gguf" in layer["mediaType"])
    if layer["digest"] != "sha256:" + weight_digest:
        raise ValueError("unexpected GGUF in manifest")
    blob = Request(f"{base}blobs/{layer['digest']}", headers=headers)
    part = args.output.with_suffix(".part")
    with urlopen(blob, timeout=120) as body, part.open("wb") as out:
        digest = hashlib.sha256()
        copied = 0
        while chunk := body.read(1024 * 1024):
            out.write(chunk)
            digest.update(chunk)
            copied += len(chunk)
    if digest.hexdigest() != weight_digest or copied != layer["size"]:
        raise ValueError("GGUF size or digest mismatch")
    part.replace(args.output)
    args.output.with_suffix(".manifest.json").write_bytes(manifest_bytes)
    print(f"verified {args.output} ({copied} bytes, SHA-256 {weight_digest})")


if __name__ == "__main__":
    main()
