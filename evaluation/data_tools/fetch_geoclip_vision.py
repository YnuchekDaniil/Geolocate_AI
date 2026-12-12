"""Fetch only the published CLIP vision tensors needed by GeoCLIP."""
import json
import struct
from concurrent.futures import ThreadPoolExecutor

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from models.geoclip_world import BACKBONE

SOURCE = "https://huggingface.co/openai/clip-vit-large-patch14/resolve/32bd642/"
CHUNK = 12 * 1024**2


def fetch(first, end):
    with requests.Session() as session:
        retry = Retry(total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        with session.get(SOURCE + "model.safetensors", headers={"Range": f"bytes={first}-{end - 1}"},
                         timeout=(20, 45)) as response:
            response.raise_for_status()
            interval = response.headers.get("Content-Range", "").split("/")[0]
            if response.status_code != 206 or interval != f"bytes {first}-{end - 1}" or len(response.content) != end - first:
                raise ValueError(f"Incorrect server response for byte range {first}-{end - 1}")
            return response.content


def main():
    BACKBONE.mkdir(exist_ok=True)
    for name in ("config.json", "preprocessor_config.json"):
        path = BACKBONE / name
        if not path.is_file():
            response = requests.get(SOURCE + name, timeout=30)
            response.raise_for_status()
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(response.json()), encoding="utf-8")
            temporary.replace(path)
    target = BACKBONE / "model.safetensors"
    if target.is_file():
        return
    header_len = struct.unpack("<Q", fetch(0, 8))[0]
    original = json.loads(fetch(8, 8 + header_len))
    tensors = sorted(((name, metadata) for name, metadata in original.items()
                      if name.startswith(("vision_model.", "visual_projection."))),
                     key=lambda item: item[1]["data_offsets"][0])
    if len(tensors) < 300:
        raise ValueError("The published vision tensors are missing")
    offsets, ranges = {}, []
    written = 0
    for name, metadata in tensors:
        start, end = metadata["data_offsets"]
        length = end - start
        offsets[name] = dict(metadata, data_offsets=[written, written + length])
        if ranges and start == ranges[-1][1]:
            ranges[-1] = ranges[-1][0], end, ranges[-1][2]
        else:
            ranges.append((start, end, written))
        written += length
    header = json.dumps(dict(offsets, __metadata__={"format": "pt"}), separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    prefix = struct.pack("<Q", len(header)) + header
    parts = [(8 + header_len + i, 8 + header_len + min(i + CHUNK, end), pos + i - start)
             for start, end, pos in ranges for i in range(start, end, CHUNK)]
    temporary = target.with_suffix(".partial")
    checkpoint = BACKBONE / "vision_download_progress.json"
    completed = set(json.loads(checkpoint.read_text()) if checkpoint.is_file() and temporary.is_file() else [])
    print(f"Vision tensors: {written / 1e9:.2f} GB, {len(parts)} chunks, {len(completed)} already present", flush=True)

    def download(index):
        first, end, dest = parts[index]
        return index, dest, fetch(first, end)

    with temporary.open("r+b" if completed else "w+b") as output, ThreadPoolExecutor(max_workers=5) as pool:
        output.write(prefix)
        output.truncate(len(prefix) + written)
        for index, destination, data in pool.map(download, [i for i in range(len(parts)) if i not in completed]):
            output.seek(len(prefix) + destination)
            output.write(data)
            output.flush()
            completed.add(index)
            progress = checkpoint.with_suffix(".tmp")
            progress.write_text(json.dumps(sorted(completed)))
            progress.replace(checkpoint)
            if len(completed) % 12 == 0:
                print(f"Vision chunks: {len(completed)}/{len(parts)}", flush=True)
    temporary.replace(target)
    print(target, flush=True)


if __name__ == "__main__":
    main()
