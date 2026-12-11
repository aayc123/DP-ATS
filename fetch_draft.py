"""Fetch the fixed Qwen2.5-0.5B-Instruct checkpoint and verify official blob hashes."""
import hashlib
import json
from pathlib import Path
import subprocess

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
DEST = Path(__file__).resolve().parent / "models/Qwen2.5-0.5B-Instruct"
DEST.mkdir(parents=True, exist_ok=True)
info = json.loads(subprocess.check_output(["curl", "-fsSL", "--max-time", "40",
    f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"]))
assert info["sha"] == REV
for entry in info["siblings"]:
    name = entry["rfilename"]
    if name not in {"LICENSE", "config.json", "generation_config.json", "model.safetensors",
                    "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"}:
        continue
    path = DEST / name
    candidate = path if path.exists() else path.with_suffix(path.suffix + ".part")
    if not path.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15", "--max-time",
                        "600", "-o", str(candidate),
                        f"https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true"], check=True)
    assert candidate.stat().st_size == entry["size"], name
    checksum = hashlib.sha256() if "lfs" in entry else hashlib.sha1(f"blob {entry['size']}\0".encode())
    with candidate.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            checksum.update(chunk)
    assert checksum.hexdigest() == (entry["lfs"]["sha256"] if "lfs" in entry else entry["blobId"]), name
    if candidate != path:
        candidate.replace(path)
    print(name, entry["size"], flush=True)
