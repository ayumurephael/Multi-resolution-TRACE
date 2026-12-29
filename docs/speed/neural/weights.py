import hashlib
import requests
import json
import sys
import os
import concurrent.futures as cf
import time
from pathlib import Path

spec = [
    (
        "tifad",
        "vilhess/patch-anomaly-detector/resolve/720dc5bbbde2451456d02a12f63de15b4d869e2f/model.pt",
        31957759,
        "f534f303adc40214d09b5d90711d15697e0dc1fd47b4d0f260acf22f510578b2",
    ),
    (
        "anlu",
        "thu-sail-lab/Anlu/resolve/main/model.safetensors",
        379487836,
        "aad7c29293665fc9c6dbed7db2798cf9d1986ba4fc53694d1bd2c7e9f90388d8",
    ),
    (
        "ve-u",
        "yyyang0/VETime_tsb-ad/resolve/main/VEtime_uni.pth",
        678234323,
        "9769f772e68c5e808b7ad56416b01e927dc21b6005d8f77905bac645e709a451",
    ),
    (
        "ve-m",
        "yyyang0/VETime_tsb-ad/resolve/main/VEtime_multi.pth",
        690843644,
        "df6253f214c43be00501f6bcc4664d50ec970ea988692793b8ab54888cc95d3e",
    ),
    (
        "gpt2",
        "openai-community/gpt2/resolve/main/model.safetensors",
        548105171,
        "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    ),
    (
        "moment",
        "AutonLab/MOMENT-1-base/resolve/main/model.safetensors",
        453940120,
        "1a436826ffe618273ec62b9656dc4cab8edc470364f104e90542a4ebc14fb825",
    ),
    (
        "timesfm",
        "google/timesfm-1.0-200m-pytorch/resolve/main/torch_model.ckpt",
        814370168,
        "e6f83ebb8f448b66ad49d61b2f73aea0f68ffb20a83f1695c30badb1a5792eeb",
    ),
    (
        "llama",
        "time-series-foundation-models/Lag-Llama/resolve/main/lag-llama.ckpt",
        29488819,
        "b5a5c4b8a0cfe9b81bdac35ed5d88b5033cd119b5206c28e9cd67c4b45fb2c96",
    ),
    (
        "chronos",
        "amazon/chronos-t5-base/resolve/main/model.safetensors",
        805530528,
        "44a2eef44aa13d9048a625ea289beb1ea5d709d7b2044f72134c974132644bf2",
    ),
]


def obtain(spec):
    key, src, size, sha = spec
    hub = os.environ.get("HUB", "https://huggingface.co") + "/"
    target = Path("pretrained") / key
    target.mkdir(parents=True, exist_ok=True)
    name = src.split("/")[-1]
    dest = target / name
    uri = hub + src
    if key in ("moment", "gpt2", "chronos"):
        config = target / "config.json"
        expected = json.loads(
            Path(__file__).with_name("weights.sha256.json").read_text()
        )[config.as_posix()]
        if (
            not config.is_file()
            or hashlib.sha256(config.read_bytes()).hexdigest() != expected
        ):
            req = requests.get(uri.rsplit("/", 1)[0] + "/config.json", timeout=25)
            req.raise_for_status()
            if hashlib.sha256(req.content).hexdigest() != expected:
                raise RuntimeError(f"Configuration digest changed for {key}")
            config.write_bytes(req.content)
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
        return
    if (
        Path(name).exists()
        and Path(name).stat().st_size == size
        and hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha
    ):
        dest.hardlink_to(Path(name))
        print("done local", key, flush=True)
        return
    step = 8 << 20
    path = target / (name + ".part")
    with path.open("wb") as f:
        f.truncate(size)

    def part(i):
        j = min(size, i + step)
        for trial in range(4):
            try:
                with requests.get(
                    uri,
                    headers={"Range": f"bytes={i}-{j - 1}"},
                    stream=True,
                    timeout=(12, 24),
                ) as r:
                    if r.status_code != 206 or not r.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {i}-{j - 1}/"):
                        raise RuntimeError(
                            (r.status_code, r.headers.get("Content-Range", "")[:50])
                        )
                    data = r.content
                    assert len(data) == j - i
                with path.open("r+b") as f:
                    f.seek(i)
                    f.write(data)
                print(key, i, "ok", flush=True)
                return
            except Exception as e:
                print(
                    key,
                    i,
                    "issue",
                    type(e).__name__,
                    str(e)[:65] if isinstance(e, RuntimeError) else "",
                    flush=True,
                )
                if trial == 3:
                    raise
                time.sleep(2)

    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(part, range(0, size, step)))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    path.rename(dest)
    print("done", key, flush=True)


if __name__ == "__main__":
    keys = set(sys.argv[1:])
    unknown = keys - {s[0] for s in spec}
    if unknown:
        raise ValueError(f"Unknown model keys: {unknown}")
    with cf.ThreadPoolExecutor(3) as p:
        list(p.map(obtain, [s for s in spec if not keys or s[0] in keys]))
