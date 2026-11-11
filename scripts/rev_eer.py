#!/usr/bin/env python3
"""Revision E2: speaker verification EER of each embedding model the six configurations use, Nepali (OpenSLR 54,
NepDiar-Sim speakers) against English (LibriSpeech, the distinct-speaker twin's speakers), same trial design.
  select OUT TWIN_TSV         20 F + 20 M speakers per language and the Nepali files to fetch (OUT/nepali_files.txt)
  crops OUT --nep-audio D --libri D --lo S --hi S    8 crops per speaker, trimmed speech cut to a seeded length in [lo, hi]
  embed OUT --model onnx|sherpa|pyannote31|community1   (run in the env that model needs)
  trials OUT                  cosine score of every trial and model -> OUT/trials.csv (shipped; the embeddings are not)
  score OUT/trials.csv        EER and speaker bootstrap -> results/rev_e2_eer.csv
Design (fixed before any score): speakers seeded per sex; per speaker 8 utterances in seeded order whose trimmed speech
reaches the crop length; every same-speaker pair is a target trial (1,120); 1,120 non-target pairs, half same-sex,
drawn on speaker and crop positions, so both languages get the identical trial layout."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT

SEED, N_PER_SEX, K, N_BOOT = 2083, 20, 8, 2000
NEP_REL = ROOT / "data/nepali_sim/release"
LANGS = ("nepali", "english")
MODELS = ("onnx", "sherpa", "pyannote31", "community1")


def nep_fids():
    fids = {}
    for r in csv.DictReader(open(NEP_REL / "placement.tsv"), delimiter="\t"):
        fids.setdefault(r["speaker"], set()).add(r["slr54_file_id"])
    return fids


def select(out, twin_tsv):
    rng = np.random.default_rng([SEED, 2])
    f0 = [r for r in csv.DictReader(open(ROOT / "results/sim_sex_f0_speakers.csv")) if r["set"] == "nepsim" and r["uncertain"] == "0"]
    sex_e = {}
    for r in csv.DictReader(open(twin_tsv), delimiter="\t"):
        sex_e.update(zip(r["speakers"].split(), r["sexes"]))
    pick = {}
    for lang, sex in (("nepali", {r["speaker"]: r["call"] for r in f0}), ("english", sex_e)):
        pick[lang] = [str(s) for g in "FM" for s in rng.permutation(sorted(k for k, v in sex.items() if v == g))[:N_PER_SEX]]
    fids = nep_fids()
    files = []
    for s in pick["nepali"]:
        files += list(rng.permutation(sorted(fids[s]))[:40])
    out.mkdir(parents=True, exist_ok=True)
    (out / "speakers.json").write_text(json.dumps(pick, indent=1))
    (out / "nepali_files.txt").write_text("\n".join(files) + "\n")
    print(f"{len(files)} nepali files to fetch")


def crops(out, nep_audio, libri, lo, hi):
    import soundfile as sf
    from check_nepali_speakers import trim
    pick = json.loads((out / "speakers.json").read_text())
    nep_files = {Path(p).stem: p for p in Path(nep_audio).rglob("*.flac")}
    fids = nep_fids()
    rng = np.random.default_rng([SEED, 3])
    lengths = rng.uniform(lo, hi, size=len(pick["nepali"]) * K)  # one length list, used by both languages
    audio, meta = {}, []
    for lang in LANGS:
        for si, s in enumerate(pick[lang]):
            if lang == "nepali":
                cand = sorted(fids[s] & set(nep_files))
                paths = [nep_files[c] for c in cand]
            else:
                paths = sorted(Path(libri).glob(f"LibriSpeech/*/{s}/*/*.flac"))
            paths = list(np.random.default_rng([SEED, 5, si]).permutation([str(p) for p in paths]))
            got = 0
            for p in paths:
                if got == K:
                    break
                x, sr = sf.read(p, dtype="float32")
                if sr != 16000:
                    sys.exit(f"{p}: {sr} Hz, the trim and the models need 16 kHz")
                speech = np.concatenate([x[a * 16:b * 16] for a, b in trim(x)] or [np.zeros(0, np.float32)])
                n = int(lengths[si * K + got] * sr)
                if len(speech) < n:
                    continue
                key = f"{lang}/{s}/{got}"
                audio[key] = speech[:n]
                meta.append({"key": key, "lang": lang, "speaker": s, "spk_idx": si, "pos": got, "file": Path(p).name, "sec": n / sr})
                got += 1
            if got < K:
                sys.exit(f"{lang} {s}: only {got} utterances reach their crop length")
    np.savez(out / "crops.npz", **audio)
    (out / "crops.json").write_text(json.dumps(meta, indent=0))
    print(f"{len(meta)} crops, {lo}-{hi} s")


def embed(out, model):
    data = np.load(out / "crops.npz")
    keys = sorted(data.files)
    if model == "onnx":
        from run_wespeaker_spectral import EMB_MODEL, Embedder
        f = Embedder(EMB_MODEL)
    elif model == "sherpa":
        import sherpa_onnx
        from run_sherpa_onnx import EMB_MODEL_CMN
        ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB_MODEL_CMN), num_threads=1))

        def f(x):
            st = ext.create_stream()
            st.accept_waveform(16000, x)
            st.input_finished()
            return np.array(ext.compute(st))
    else:
        import torch
        from pyannote.audio import Inference, Model
        torch.set_num_threads(2)
        from run_pyannote_gated import REVISIONS, find_token
        tok = find_token()
        if model == "pyannote31":  # the embedding model 3.1's config names, at the commit the runs read from the cache
            m = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM@837717ddb9ff5507820346191109dc79c958d614", use_auth_token=tok)
        else:
            m = Model.from_pretrained("pyannote/speaker-diarization-community-1", subfolder="embedding",
                                      revision=REVISIONS["community-1"], token=tok)
        inf = Inference(m, window="whole")
        f = lambda x: np.asarray(inf({"waveform": torch.from_numpy(x)[None], "sample_rate": 16000})).ravel()
    np.savez(out / f"emb_{model}.npz", **{k: f(data[k]) for k in keys})
    print(f"{model}: {len(keys)} embeddings")


def eer(sc, lab, w):
    o = np.argsort(sc)
    sc, lab, w = sc[o], lab[o], w[o]
    miss = np.cumsum(w * lab) / np.sum(w * lab)  # targets at or below each threshold
    fa = 1 - np.cumsum(w * (1 - lab)) / np.sum(w * (1 - lab))
    i = np.argmin(np.abs(miss - fa))
    return float((miss[i] + fa[i]) / 2)


def trials(out):
    """Cosine score of every trial for every model -> OUT/trials.csv, keyed by speaker id; the embeddings stay local."""
    meta, pick = json.loads((out / "crops.json").read_text()), json.loads((out / "speakers.json").read_text())
    n_spk = 2 * N_PER_SEX
    rng = np.random.default_rng([SEED, 4])
    tr = [(s, a, s, b) for s in range(n_spk) for a in range(K) for b in range(a + 1, K)]
    n_tgt = len(tr)
    while len(tr) < 2 * n_tgt:
        same = len(tr) % 2 == 0
        a = int(rng.integers(n_spk))
        b = int(rng.integers(n_spk))
        if a != b and ((a < N_PER_SEX) == (b < N_PER_SEX)) == same:
            tr.append((a, int(rng.integers(K)), b, int(rng.integers(K))))
    with open(out / "trials.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lang", "spk_a", "crop_a", "spk_b", "crop_b", *MODELS])
        for lang in LANGS:
            idx = {(m["spk_idx"], m["pos"]): m["key"] for m in meta if m["lang"] == lang}
            sc = []
            for model in MODELS:
                emb = np.load(out / f"emb_{model}.npz")
                E = {k: emb[k] / np.linalg.norm(emb[k]) for k in idx.values()}
                sc.append([E[idx[(a, i)]] @ E[idx[(b, j)]] for a, i, b, j in tr])
            w.writerows([lang, pick[lang][a], i, pick[lang][b], j, *(str(c[t]) for c in sc)] for t, (a, i, b, j) in enumerate(tr))


def score(trials_csv):
    pick = json.loads((trials_csv.parent / "speakers.json").read_text())
    rows = list(csv.DictReader(open(trials_csv)))
    n_spk = 2 * N_PER_SEX
    res, boots, out = {}, {}, []
    for lang in LANGS:
        pos = {s: i for i, s in enumerate(pick[lang])}
        R = [r for r in rows if r["lang"] == lang]
        a, b = np.array([pos[r["spk_a"]] for r in R]), np.array([pos[r["spk_b"]] for r in R])
        lab = (a == b).astype(float)
        samesex = (a < N_PER_SEX) == (b < N_PER_SEX)
        for model in MODELS:
            sc = np.array([float(r[model]) for r in R])
            res[model, lang] = (eer(sc, lab, np.ones(len(sc))), eer(sc[samesex], lab[samesex], np.ones(samesex.sum())))
            br = np.random.default_rng([0, LANGS.index(lang)])
            bs = []
            for _ in range(N_BOOT):  # resample speakers within sex; a trial counts once per pair of draws
                m = np.zeros(n_spk)
                np.add.at(m, np.r_[br.integers(0, N_PER_SEX, N_PER_SEX), br.integers(N_PER_SEX, n_spk, N_PER_SEX)], 1)
                bs.append(eer(sc, lab, np.where(lab == 1, m[a], m[a] * m[b])))
            boots[model, lang] = np.array(bs)
    for model in MODELS:
        for lang, e, bt in [(l, res[model, l], boots[model, l]) for l in LANGS] + [
                ("nepali_minus_english", tuple(np.subtract(res[model, "nepali"], res[model, "english"])), boots[model, "nepali"] - boots[model, "english"])]:
            lo, hi = np.percentile(bt, [2.5, 97.5])
            out.append({"model": model, "lang": lang, "eer": round(e[0], 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "eer_same_sex_nontargets": round(e[1], 4)})
    with open(ROOT / "results/rev_e2_eer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{int(lab.sum())} target, {len(lab) - int(lab.sum())} non-target trials per language")


if __name__ == "__main__":
    st, out = sys.argv[1], Path(sys.argv[2])
    a = sys.argv[3:]
    if st == "select":
        select(out, a[0])
    elif st == "crops":
        crops(out, a[a.index("--nep-audio") + 1], a[a.index("--libri") + 1], float(a[a.index("--lo") + 1]), float(a[a.index("--hi") + 1]))
    elif st == "embed":
        embed(out, a[a.index("--model") + 1])
    elif st == "trials":
        trials(out)
    else:
        score(out)
