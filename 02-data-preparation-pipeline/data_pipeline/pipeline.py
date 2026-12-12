"""Convert private Hub audio into a deterministic, local Coqui manifest."""
import hashlib
import io
import json
import math
import random
import shutil
import string
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 22050
MIN_SECONDS, MAX_SECONDS = 0.40, 6.2
HOP = 256
PIPELINE_VERSION = 2
VALIDATION_RATIO = 0.02
SPLIT_SEED = 42
SPLIT_POLICY = {
    "validation_ratio": VALIDATION_RATIO,
    "seed": SPLIT_SEED,
    "strategy": "per-speaker-top-up",
}
REPOS = {'bn': 'RizitoREE/bengali-tts', 'en': 'RizitoREE/english-tts'}
# Assigned Bengali letters/marks/numbers, including canonically decomposed forms.
BENGALI = ''.join(chr(i) for i in range(0x0980, 0x0A00)
                  if ud.category(chr(i))[0] in 'LMN')
PUNCT = string.punctuation + ' ।॥…–—‘’“”«»„’\u200c\u200d'
BASE_CHARS = ''.join(sorted(set(BENGALI + string.ascii_letters + string.digits + PUNCT + '৳£€¥°')))


def normalize(text):
    if not isinstance(text, str):
        raise ValueError('missing normalized_text')
    # Preserve letters, case, punctuation and joiners; only canonicalize whitespace.
    return ' '.join(ud.normalize('NFC', text).split())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def char_report(counts, allowed=BASE_CHARS):
    return [{'char': c, 'codepoint': f'U+{ord(c):04X}', 'name': ud.name(c, 'UNNAMED'),
             'count': n, 'allowed': c in allowed} for c, n in sorted(counts.items())]


def decode_audio(audio, *, reject_constant=False):
    if not isinstance(audio, dict) or not audio.get('bytes'):
        raise ValueError('missing embedded audio bytes')
    with sf.SoundFile(io.BytesIO(audio['bytes'])) as f:
        if f.format not in {'WAV', 'WAVEX', 'RF64'} or f.channels != 1:
            raise ValueError('not mono WAV')
        sr = f.samplerate
        duration = len(f) / sr
        if not MIN_SECONDS <= duration <= MAX_SECONDS + 1 / sr:
            raise ValueError('duration outside bounds')
        wav = f.read(dtype='float32')
    if not np.isfinite(wav).all() or np.max(np.abs(wav)) < 1e-5:
        raise ValueError('nonfinite or silent audio')
    if reject_constant and wav.min() == wav.max():
        raise ValueError('audio has no audible variation')
    if sr != RATE:
        divisor = math.gcd(sr, RATE)
        wav = resample_poly(wav, RATE // divisor, sr // divisor).astype('float32')
    # Resampling may overshoot; scale only if necessary, not per-clip loudness normalization.
    peak = float(np.max(np.abs(wav)))
    if peak > 1:
        wav /= peak
    pcm = np.clip(np.rint(wav * 32768), -32768, 32767).astype('<i2')
    return pcm, sr


def open_sources(token, local_dirs=None, revisions=None):
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi
    local_dirs, revisions = local_dirs or {}, revisions or {}
    sources, provenance = {}, {}
    for lang, repo in REPOS.items():
        if lang in local_dirs:
            root = Path(local_dirs[lang])
            files = {s: sorted(str(p) for p in root.rglob(f'{s}-*.parquet'))
                     for s in ('train', 'validation')}
            if not all(files.values()):
                raise FileNotFoundError(f'Parquet splits missing under {root}')
            hashes = {}
            for paths in files.values():
                for filename in paths:
                    with open(filename, 'rb') as f:
                        hashes[filename] = hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _hash_file(f)
            ds = load_dataset('parquet', data_files=files, streaming=True)
            provenance[lang] = {'local_files': hashes}
        else:
            if not token:
                raise RuntimeError('Add Kaggle secret HF_TOKEN (read-only) or attach local Parquet datasets.')
            sha = HfApi(token=token).dataset_info(repo, revision=revisions.get(lang)).sha
            ds = load_dataset(repo, revision=sha, token=token, streaming=True)
            provenance[lang] = {'repo': repo, 'revision': sha}
        sources[lang] = {s: ds[s].cast_column('audio', Audio(decode=False)) for s in ('train', 'validation')}
    return sources, provenance


def _hash_file(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()



def create_speaker_aware_validation(
    samples, language="en", validation_ratio=VALIDATION_RATIO, seed=SPLIT_SEED,
):
    """Top up existing seen-speaker validation to ~2% per speaker in place."""
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")

    rng = random.Random(seed)
    train_groups, val_counts = defaultdict(list), Counter()
    for sample in samples:
        if sample['language'] != language:
            continue
        speaker = sample['speaker_name']
        if sample['split'] == 'train':
            train_groups[speaker].append(sample)
        elif sample['split'] == 'validation':
            val_counts[speaker] += 1

    moved = 0
    for speaker in sorted(train_groups):
        rows = sorted(train_groups[speaker], key=lambda x: x['id'])
        existing = val_counts[speaker]
        total = len(rows) + existing
        target = max(1, round(total * validation_ratio))
        # Preserve original seen-speaker validation and at least one train row.
        additional = min(len(rows) - 1, max(0, target - existing))
        for sample in rng.sample(rows, additional):
            # ID and WAV path identify the original source row; only split changes.
            sample['split'] = 'validation'
            moved += 1

    print(f"Speaker-aware split: {language}, {moved} additional validation samples")
    return moved


def finalize_prepared_data(root, samples, rejected, counts, raw_counts, split_counts, provenance):
    """Finalize preprocessed metadata; also supports recovery from a failed v1 run."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        raise RuntimeError('Manifest already exists; use prepare() to load it or choose a new cache directory.')

    # Do not mutate the recovered traceback state. Remove only the old final-stage
    # speaker exclusions, which are recalculated below from the original samples.
    samples = [dict(x) for x in samples]
    rejected = [dict(x) for x in rejected if x['reason'] != 'validation-only speaker']
    known = {x['speaker_name'] for x in samples if x['split'] == 'train'}
    holdout, kept = [], []
    for x in samples:
        if x['split'] == 'validation' and x['speaker_name'] not in known:
            holdout.append(x)
            rejected.append({'id': x['id'], 'reason': 'validation-only speaker'})
        else:
            kept.append(x)

    if sum(split_counts.values()) != len(kept) + len(rejected):
        raise ValueError('Row accounting mismatch; use original pre-filter samples and rejection records.')

    moved = {lang: create_speaker_aware_validation(kept, language=lang) for lang in REPOS}
    kept_counts = Counter(f"{x['language']}/{x['split']}" for x in kept)
    known_after = {x['speaker_name'] for x in kept if x['split'] == 'train'}
    print('Rows seen (source splits):', dict(split_counts))
    print('Rows kept (final splits):', dict(kept_counts))
    if known_after != known:
        raise ValueError('Speaker-aware split removed a training speaker')
    for lang in REPOS:
        for split in ('train', 'validation'):
            if not kept_counts[f'{lang}/{split}']:
                raise ValueError(f'No usable rows for {lang}/{split}')
        train_speakers = {x['speaker_name'] for x in kept if x['language'] == lang and x['split'] == 'train'}
        val_speakers = {x['speaker_name'] for x in kept if x['language'] == lang and x['split'] == 'validation'}
        if not val_speakers.issubset(train_speakers):
            raise ValueError(f'Unknown validation speakers for {lang}')

    # The original preprocessing already deduplicates globally. Recheck before
    # publishing metadata, including when recovering from an interrupted run.
    if len({x['sha256'] for x in samples}) != len(samples):
        raise ValueError('Duplicate waveforms in prepared samples')
    if len({x['id'] for x in samples}) != len(samples):
        raise ValueError('Duplicate IDs in prepared samples')
    if any(not (root / x['audio_file']).is_file() for x in samples):
        raise RuntimeError('Prepared WAV files missing; rerun preprocessing.')

    report = {
        'rows_seen': dict(split_counts),
        'rows_kept': dict(kept_counts),
        'speakers': len(known_after),
        'hours': sum(x['frames'] for x in kept) / RATE / 3600,
        'original_rates': dict(Counter(str(x['original_rate']) for x in kept)),
        'hours_by_language': {lang: sum(x['frames'] for x in kept if x['language'] == lang) / RATE / 3600 for lang in REPOS},
        'train_speakers_by_language': {lang: len({x['speaker_name'] for x in kept if x['language'] == lang and x['split'] == 'train'}) for lang in REPOS},
        'validation_speakers_by_language': {lang: len({x['speaker_name'] for x in kept if x['language'] == lang and x['split'] == 'validation'}) for lang in REPOS},
        'validation_ratio_by_language': {lang: kept_counts[f'{lang}/validation'] / (kept_counts[f'{lang}/train'] + kept_counts[f'{lang}/validation']) for lang in REPOS},
        'rows_moved_to_validation': moved,
        'unseen_speaker_holdout_by_language': {lang: sum(x['language'] == lang for x in holdout) for lang in REPOS},
        'rejection_reasons': dict(Counter(x['reason'] for x in rejected)),
    }
    # Holdout rows are excluded from training and validation, and counted in
    # rejected.json for backward-compatible reporting (not a second rejection).
    write_json(root / 'unseen_speaker_holdout.json', holdout)
    write_json(root / 'rejected.json', rejected)
    write_json(root / 'data_report.json', report)
    write_json(root / 'characters_raw.json', char_report(raw_counts))
    write_json(root / 'characters_normalized.json', char_report(counts))
    manifest = {'pipeline_version': PIPELINE_VERSION, 'split_policy': dict(SPLIT_POLICY),
                'provenance': provenance, 'rate': RATE, 'samples': kept,
                'report': report, 'character_counts': dict(counts)}
    write_json(manifest_path, manifest)
    return manifest


def prepare(root, sources, provenance):
    from tqdm.auto import tqdm
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        old = read_json(manifest_path)
        if (old['provenance'] != provenance or old['rate'] != RATE
                or old.get('pipeline_version') != PIPELINE_VERSION
                or old.get('split_policy') != SPLIT_POLICY):
            raise RuntimeError('Prepared data provenance or split policy changed. Choose a new cache directory.')
        holdout_path = root / 'unseen_speaker_holdout.json'
        if not holdout_path.is_file() or any(
            not (root / x['audio_file']).is_file()
            for x in old['samples'] + read_json(holdout_path)
        ):
            raise RuntimeError('Prepared cache incomplete; restore it or choose a new directory.')
        return old
    samples, rejected, counts, raw_counts, seen, split_counts = [], [], Counter(), Counter(), set(), Counter()
    # Train first across BOTH languages: never admit a duplicate waveform into validation.
    for split in ('train', 'validation'):
        for lang in REPOS:
            for i, row in enumerate(tqdm(sources[lang][split], desc=f'{lang}/{split}')):
                uid = f'{lang}/{split}/{i:08d}'
                split_counts[f'{lang}/{split}'] += 1
                raw = row.get('normalized_text')
                if isinstance(raw, str):
                    raw_counts.update(raw)
                try:
                    text = normalize(raw)
                    counts.update(text)  # Audit all text rows, even rejected audio rows.
                    if not text:
                        raise ValueError('empty text')
                    if any(ud.category(c) in ('Cc', 'Cs') for c in text):
                        raise ValueError('control or surrogate character')
                    sid = row.get('speaker_id')
                    source = row.get('source_dataset')
                    if not isinstance(sid, int) or isinstance(sid, bool) or not isinstance(source, str) or not source.strip():
                        raise ValueError('invalid speaker ID or source')
                    pcm, original_rate = decode_audio(row.get('audio'))
                    # MAS requires at least as many acoustic frames as input tokens (with blanks).
                    if 2 * len(text) + 1 > len(pcm) // HOP:
                        raise ValueError('too many text tokens for audio frames')
                    digest = hashlib.sha256(pcm.tobytes()).hexdigest()
                    if digest in seen:
                        raise ValueError('duplicate waveform')
                except (ValueError, TypeError, sf.LibsndfileError) as exc:
                    rejected.append({'id': uid, 'reason': str(exc)})
                    continue
                if shutil.disk_usage(root).free < 512 * 1024**2:
                    raise OSError('Insufficient storage for WAV export; use a larger cache volume.')
                rel = f'wav/{uid}.wav'
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix('.tmp.wav')
                sf.write(temp, pcm, RATE, subtype='PCM_16')
                temp.replace(target)
                seen.add(digest)
                # JSON-encoded tuple prevents collisions across independently numbered corpora.
                speaker = json.dumps([lang, source, sid], ensure_ascii=False, separators=(',', ':'))
                samples.append({'id': uid, 'text': text, 'speaker_name': speaker, 'language': lang,
                                'split': split, 'audio_file': rel, 'audio_unique_name': uid,
                                'frames': len(pcm), 'original_rate': original_rate, 'sha256': digest})
    return finalize_prepared_data(
        root, samples, rejected, counts, raw_counts, split_counts, provenance,
    )


def select_samples(manifest, root, limit_train=None, limit_eval=None, seed=54321):
    rng = random.Random(seed)
    root = Path(root).resolve()
    selected = {}
    for split, limit in [('train', limit_train), ('validation', limit_eval)]:
        rows = []
        for lang in REPOS:
            pool = [x for x in manifest['samples'] if x['split'] == split and x['language'] == lang]
            if split == 'validation':
                known = {x['speaker_name'] for x in selected['train']}
                pool = [x for x in pool if x['speaker_name'] in known]
            rng.shuffle(pool)
            if limit is not None:
                pool = pool[:limit]
            if not pool:
                raise ValueError(f'No {lang}/{split} samples; increase smoke subset.')
            rows.extend(pool)
        rng.shuffle(rows)
        selected[split] = [{**x, 'audio_file': str(root / x['audio_file']), 'root_path': str(root)} for x in rows]
    return selected['train'], selected['validation']
