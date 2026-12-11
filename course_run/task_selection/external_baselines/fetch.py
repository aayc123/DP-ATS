"""Download only the inference files for the two external baselines."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

MODELS = {
    "rag": ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130"),
    "lingua": ("microsoft/llmlingua-2-xlm-roberta-large-meetingbank", "ebaba9b0e874dadd3003ffcff828e4397e568089"),
}
STORE = Path(__file__).resolve().parents[3] / "models"
FILES = {"config.json", "model.safetensors", "modules.json", "1_Pooling/config.json",
         "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
         "sentence_bert_config.json", "config_sentence_transformers.json"}


def fetch(key):
    model, revision = MODELS[key]
    dst = STORE / model.split("/")[-1]
    info = json.loads(subprocess.check_output(["curl","-fsSL","--retry","2",
                      f"https://huggingface.co/api/models/{model}/revision/{revision}?blobs=true"]))
    assert info["sha"] == revision
    for row in info["siblings"]:
        name = row["rfilename"]
        if name not in FILES:
            continue
        path = dst / name
        path.parent.mkdir(exist_ok=True, parents=True)
        candidate = path if path.exists() else path.with_suffix(path.suffix + ".part")
        if not path.exists():
            subprocess.run(["curl","-fsSL","--retry","2","--max-time","600","-o",str(candidate),
                            f"https://huggingface.co/{model}/resolve/{revision}/{name}?download=true"],check=True)
        assert candidate.stat().st_size == row["size"], name
        hash_ = hashlib.sha256() if "lfs" in row else hashlib.sha1(f"blob {row['size']}\0".encode())
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(4*1024*1024),b""):
                hash_.update(chunk)
        assert hash_.hexdigest() == (row["lfs"]["sha256"] if "lfs" in row else row["blobId"]), name
        if candidate != path:
            candidate.replace(path)
        print(key, name, row["size"], flush=True)


if __name__ == "__main__":
    fetch(sys.argv[1])
