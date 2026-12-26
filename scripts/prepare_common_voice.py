import csv
import io
import json
import random
import re
import shutil
import sys
import tarfile
import unicodedata
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq

archives, audio, job, mode, limit, seed, sources = sys.argv[1:]
archives, audio, job = map(Path, (archives, audio, job))
limit, seed = int(limit), int(seed)
sources = json.loads(sources)
rng = random.Random(seed)

def text_key(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())

def tsv_tables(archive, names):
    with tarfile.open(archive, 'r:gz') as tar:
        tables = {}
        for member in tar:
            name = PurePosixPath(member.name).name
            if member.isfile() and name in names:
                with io.TextIOWrapper(tar.extractfile(member), encoding='utf-8-sig', newline='') as stream:
                    if name in tables:
                        raise ValueError(f'Duplicate TSV in {archive.name}: {name}')
                    tables[name] = list(csv.DictReader(stream, delimiter='\t'))
    return tables

def normalized(rows, kind, file_key, transcript_key):
    clips = {}
    for row in rows:
        name = row[file_key].strip()
        text = row[transcript_key].strip()
        if not re.fullmatch(r'[A-Za-z0-9_.-]+\.mp3', name, re.I) or not text_key(text):
            continue
        path = f'{kind}/{name[:-4]}'
        clips[path] = {'path': path, 'text': text, 'lang': 'tr',
                       'client_id': row['client_id'].strip() or path}
    return list(clips.values())

scripted = archives / sources['scripted'][1]
sps = archives / sources['spontaneous'][1]
tables = tsv_tables(scripted, {'validated.tsv', 'dev.tsv', 'test.tsv'})
test = normalized(tables['test.tsv'], 'scripted', 'path', 'sentence')
dev = normalized(tables.get('dev.tsv', []), 'scripted', 'path', 'sentence')
held_out = {text_key(r['text']) for r in [*dev, *test]}
held_speakers = {r['client_id'] for r in [*dev, *test]}
eligible = [r for r in normalized(tables['validated.tsv'], 'scripted', 'path', 'sentence')
            if r['client_id'] not in held_speakers and text_key(r['text']) not in held_out]
rng.shuffle(eligible)

sps_rows = tsv_tables(sps, {'ss-corpus-tr.tsv'})['ss-corpus-tr.tsv']
spontaneous = normalized(
    [r for r in sps_rows if int(r.get('votes') or 0) > 0
     and (r.get('split') or '').lower() not in {'dev', 'test'}
     and text_key(r['transcription']) not in held_out],
    'spontaneous', 'audio_file', 'transcription',
)
batches = {'scripted': eligible[:512 if mode == 'smoke' else limit],
           'spontaneous': spontaneous}

def extract_selected(archive, kind, rows):
    dest = audio / kind
    dest.mkdir(exist_ok=True)
    wanted = {PurePosixPath(r['path']).name + '.mp3' for r in rows}
    missing = {name for name in wanted if not (dest / name).is_file()}
    if not missing:
        return
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            name = PurePosixPath(member.name).name
            if not member.isfile() or name not in missing:
                continue
            path = dest / name
            partial = path.with_suffix('.part')
            with tar.extractfile(member) as src, partial.open('wb') as out:
                shutil.copyfileobj(src, out)
            if partial.stat().st_size != member.size:
                raise RuntimeError(f'Incomplete audio file for {kind}')
            partial.replace(path)
            missing.remove(name)
            if not missing:
                break
    if missing:
        raise RuntimeError(f'{len(missing)} {kind} clips missing from the archive')

if not test:
    raise RuntimeError('The scripted corpus has no official test transcripts.')
summary = {}
for kind, rows in batches.items():
    if not rows:
        raise RuntimeError(f'No eligible {kind} training clips.')
    extract_selected(archives / sources[kind][1], kind, rows)
    pq.write_table(pa.Table.from_pylist(rows), job / f'{kind}.parquet')
    summary[kind] = {'selected_clips': len(rows), 'dataset_id': sources[kind][0]}
    print(f'{kind}: {len(rows):,} training clips')
pq.write_table(pa.Table.from_pylist([{'text': r['text']} for r in test]), job / 'test.parquet')
(job / 'source-summary.json').write_text(json.dumps(summary, indent=2))
print(f'{len(test):,} official scripted test transcripts reserved')
