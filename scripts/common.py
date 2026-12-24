"""Shared helpers: RTTM I/O, wav loading, resource limits."""
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent


def load_mono16k(path, target_sr=16000):
    """Load audio as mono float32 at target_sr. Uses ffmpeg for resample/downmix
    so we don't need librosa as a dependency."""
    info = sf.info(str(path))
    if info.samplerate == target_sr and info.channels == 1:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return audio[:, 0], sr
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")  # results were made with ffmpeg 4
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    audio = np.frombuffer(out, dtype="<f4").copy()
    return audio, target_sr


def write_rttm(path, segments, uri):
    """segments: list of (start, end, speaker_label)."""
    with open(path, "w") as f:
        for start, end, spk in sorted(segments, key=lambda s: s[0]):
            dur = end - start
            if dur <= 0:
                continue
            f.write(
                f"SPEAKER {uri} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>\n"
            )


def peak_rss_mb():
    """Peak RSS of this process and children, in MB.
    macOS reports ru_maxrss in bytes; Linux reports it in KB."""
    import platform
    unit = 1 if platform.system() == "Darwin" else 1024
    self_b = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    children_b = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * unit
    return (self_b + children_b) / 1024 / 1024


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.elapsed = time.time() - self.t0


def ref_num_speakers(ref_dir, uri):
    """Distinct speakers in the reference {ref_dir}/{uri}.rttm, for oracle-k runs."""
    lines = (Path(ref_dir) / f"{uri}.rttm").read_text().splitlines()
    n = len({l.split()[7] for l in lines if l.startswith("SPEAKER")})
    if n == 0:
        raise ValueError(f"no speakers in reference rttm for {uri}")
    return n


def holm(ps):
    """Holm step-down adjusted p values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def group_ci(d, groups, n_boot=10000):
    """95% percentile interval of mean d, resampling whole groups with default_rng(0)."""
    members = [np.where(groups == g)[0] for g in range(groups.max() + 1)]
    rng = np.random.default_rng(0)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(members), size=len(members))
        means[b] = d[np.concatenate([members[g] for g in pick])].mean()
    return np.percentile(means, [2.5, 97.5])


def twoway_boot(d, ge, gn, n_boot=10000):
    """pigeonhole bootstrap of mean d over crossed English speaker groups ge and Nepali speaker sets gn"""
    rng = np.random.default_rng(0)
    means, redrawn = np.empty(n_boot), 0
    b = 0
    while b < n_boot:
        ce = np.bincount(rng.integers(0, ge.max() + 1, ge.max() + 1), minlength=ge.max() + 1)
        cn = np.bincount(rng.integers(0, gn.max() + 1, gn.max() + 1), minlength=gn.max() + 1)
        w = ce[ge] * cn[gn]
        if w.sum() == 0:  # every drawn English group lost all its conversations in the Nepali draw
            redrawn += 1
            continue
        means[b] = (w * d).sum() / w.sum()
        b += 1
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(means <= 0), np.mean(means >= 0)))
    return lo, hi, p, redrawn


def groups_of(spk_lists):
    """union-find: conversations linked by any shared speaker get one group index"""
    parent = list(range(len(spk_lists)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i, spks in enumerate(spk_lists):
        for s in spks:
            if s in first:
                parent[find(i)] = find(first[s])
            else:
                first[s] = i
    roots = sorted({find(i) for i in range(len(spk_lists))})
    return np.array([roots.index(find(i)) for i in range(len(spk_lists))])
