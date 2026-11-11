#!/usr/bin/env python3
"""Fetch only what the revision experiments need, writing a sha256 line per kept file to <dest>/SHA256SUMS.
  zip URL --dest D --names-file F                 pull single members (named by file stem) out of a remote zip with HTTP range requests
  parquet URL... --dest D --subset S [--speakers-file F]   LibriSpeech from the Hugging Face parquet copy (openslr/librispeech_asr),
                                                  reading only the row groups that hold the wanted speakers; needs pyarrow"""
import argparse
import hashlib
import http.client
import io
import struct
import sys
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def get_range(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
    for _ in range(5):
        try:
            data = urllib.request.urlopen(req, timeout=120).read()
        except (OSError, http.client.HTTPException) as e:
            print(f"retry range {a}-{b}: {e}", file=sys.stderr)
            continue
        if len(data) == b - a:
            return data
    sys.exit(f"range {a}-{b} of {url} failed")


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.url, self.pos, self.size = r.geturl(), 0, int(r.headers["Content-Length"])  # final url, so ranges skip the redirect

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        end = min(self.size, self.pos + len(b))
        if end <= self.pos:
            return 0
        data = get_range(self.url, self.pos, end)
        b[:len(data)] = data
        self.pos = end
        return len(data)


def fetch_zip(url, dest, names):
    rf = RangeFile(url)
    infos = {Path(i.filename).stem: i for i in zipfile.ZipFile(io.BufferedReader(rf, 1 << 20)).infolist() if not i.is_dir()}
    missing = [n for n in names if n not in infos]
    if missing:
        sys.exit(f"not in {url}: {missing[:5]}")

    def one(stem):
        i = infos[stem]
        name = i.filename
        # local header is 30 bytes plus name and extra field; read it and the data in one request
        raw = get_range(rf.url, i.header_offset, min(rf.size, i.header_offset + 30 + 1024 + len(name.encode()) + i.compress_size))
        nl, el = struct.unpack("<HH", raw[26:30])
        body = raw[30 + nl + el:30 + nl + el + i.compress_size]
        data = body if i.compress_type == 0 else zlib.decompressobj(-15).decompress(body)
        if zlib.crc32(data) != i.CRC:
            sys.exit(f"crc mismatch {name}")
        p = dest / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return f"{hashlib.sha256(data).hexdigest()}  {name}\n"
    with ThreadPoolExecutor(8) as ex:
        sums = list(ex.map(one, names))
    with open(dest / "SHA256SUMS", "a") as f:
        f.writelines(sums)
    print(f"{url}: kept {len(sums)} members")


def fetch_parquet(urls, dest, subset, speakers):
    import pyarrow.parquet as pq
    want = {int(s) for s in speakers} if speakers else None
    sums = []
    for url in urls:
        pf = pq.ParquetFile(io.BufferedReader(RangeFile(url), 1 << 20))
        for g in range(pf.metadata.num_row_groups):
            if want is not None and not want & set(pf.read_row_group(g, columns=["speaker_id"]).column(0).to_pylist()):
                continue
            t = pf.read_row_group(g, columns=["audio", "speaker_id", "chapter_id", "id"]).to_pylist()
            for r in t:
                if want is not None and r["speaker_id"] not in want:
                    continue
                data = r["audio"]["bytes"]
                if data[:4] != b"fLaC":
                    sys.exit(f"{r['id']} is not flac")
                name = f"LibriSpeech/{subset}/{r['speaker_id']}/{r['chapter_id']}/{r['id']}.flac"
                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                (dest / name).write_bytes(data)
                sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        print(f"{url}: {len(sums)} files so far", flush=True)
    with open(dest / "SHA256SUMS", "a") as f:
        f.writelines(sums)
    print(f"kept {len(sums)} files of {len({n.split('/')[2] for n in sums})} speakers")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["zip", "parquet"])
    ap.add_argument("url", nargs="+")
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--subset")
    ap.add_argument("--speakers-file", type=Path)
    ap.add_argument("--names-file", type=Path)
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    spk = a.speakers_file.read_text().split() if a.speakers_file else None
    if a.kind == "parquet":
        fetch_parquet(a.url, a.dest, a.subset, spk)
    else:
        fetch_zip(a.url[0], a.dest, a.names_file.read_text().split())


if __name__ == "__main__":
    main()
