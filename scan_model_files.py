#!/usr/bin/env python3
"""
scan_model_files.py - read-only safety scanner for AI model files.

Made by Antilitist and Echo (AI security assistant). MIT License.
Written after the Weight2Shell disclosure (CertiK, November 2026).

READ-ONLY: never changes, moves, renames, deletes, or loads a model.
Never unpickles anything, never imports torch, never uses the GPU.
Writes only to the --out folder. No network calls unless you pass
--civitai-lookup.

Checks
 1. .safetensors header: length, JSON, tensor offsets (overlap, gaps,
    truncation, hidden extra bytes), dtypes, and metadata that holds code,
    shell text, URLs or big base64 blobs. (stdlib only)
 2. Weight scan (needs numpy, on by default when numpy is installed):
    the Weight2Shell fingerprint. Counts bf16/fp32 subnormal values (the
    trigger uses gate weights like +/-2^-133) and huge values of about
    1e30 and up (threshold 1e29; the paper's amplifier is 2^126 ~ 8.5e37),
    plus NaN/Inf, in every tensor.
 3. Pickle files (.ckpt .pt .pth .bin .pkl): lists every import the file
    would make when loaded, using pickletools. Nothing is unpickled.
    HIGH for os/subprocess/eval/exec/getattr/socket and similar.
 4. GGUF header sanity.
 5. --nodes DIR: counts risky code patterns in plugin/custom-node folders.
 6. Optional hashes: --known-hashes CSV (sha256,source) marks files that
    match a hash you trust. --civitai-lookup asks Civitai's public API.

Cannot catch: a backdoor trained into normal-looking weights, LoRA style
poisoning, or prompt-triggered misbehaviour. No static tool can prove
weights are clean.

Exit code: 0 = nothing flagged, 1 = something to review, 2 = HIGH flag.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import pickletools
import re
import struct
import sys
import time
import zipfile

__version__ = '1.0.0'

EXTS_ST = {'.safetensors', '.sft'}
EXTS_PK = {'.ckpt', '.pt', '.pth', '.bin', '.pkl'}
EXTS_OTHER = {'.gguf', '.onnx'}
ALL_EXTS = EXTS_ST | EXTS_PK | EXTS_OTHER
SKIPNAMES = {'$recycle.bin', 'system volume information', 'windowsapps', 'node_modules',
             '.git', '__pycache__', '.venv', 'venv'}
# big game folders full of non-ML .bin files; walked only with --include-game-dirs
GAME_SKIP = {'steamapps', 'epic games', 'gog games'}
PARTIAL_RX = re.compile(r'\.(safetensors|sft|ckpt|pt|pth|gguf|bin|onnx)\.'
                        r'(part|tmp|crdownload|download|aria2|partial)$|\.crdownload$', re.I)

DTYPE_SIZE = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1,
              'U8': 1, 'U16': 2, 'U32': 4, 'U64': 8, 'BOOL': 1, 'F8_E4M3': 1, 'F8_E5M2': 1,
              'F8_E4M3FN': 1, 'F8_E8M0': 1, 'F4': 0.5, 'F6_E2M3': 0.75, 'F6_E3M2': 0.75}

SAFE_MODULE_PREFIXES = ('torch', 'collections', 'numpy', '_codecs', 'pytorch_lightning.callbacks',
                        'transformers.', 'tokenizers', 'sentencepiece', 'argparse')
SAFE_EXACT = {('builtins', 'set'), ('builtins', 'dict'), ('builtins', 'list'), ('builtins', 'tuple'),
              ('builtins', 'slice'), ('builtins', 'bytearray'), ('builtins', 'object'),
              ('builtins', 'frozenset'), ('builtins', 'complex'), ('builtins', 'float'),
              ('builtins', 'int'), ('builtins', 'str'), ('builtins', 'bool'), ('__builtin__', 'set'),
              ('copy_reg', '_reconstructor'), ('copyreg', '_reconstructor'), ('__main__', 'Namespace')}
DANGER_MODULES = {'os', 'posix', 'nt', 'subprocess', 'socket', 'requests', 'urllib', 'urllib2',
                  'http', 'runpy', 'sys', 'shutil', 'webbrowser', 'pty', 'importlib', 'pickle',
                  'marshal', 'types', 'ctypes', 'code', 'commands', 'platform', 'multiprocessing',
                  'asyncio', 'ftplib', 'telnetlib', 'smtplib', 'pip', 'setuptools', 'base64', 'zlib'}
# known ML library classes: not code-exec gadgets by themselves, reported as 'low'
LOW_MODULE_PREFIXES = ('__torch__', 'ultralytics.', 'scipy.', 'joblib.numpy_pickle', 'sklearn.',
                       'ndarray', 'omegaconf', 'typing', 'enum', 'pathlib', 'functools.partial',
                       'datetime', 'fractions', 'decimal', 'ldm.', 'pytorch_lightning',
                       'lightning_fabric', 'models.', 'utils.', 'yolo')
DANGER_BUILTINS = {'eval', 'exec', 'compile', 'getattr', 'setattr', '__import__', 'open', 'apply',
                   'execfile', 'input', 'globals', 'locals', 'vars', 'breakpoint', 'delattr'}

META_URL = re.compile(r'https?://|ftp://|\\\\[a-z0-9]', re.I)
META_CODE = re.compile(r'(import\s+os|subprocess|os\.system|powershell|cmd\.exe|/bin/sh|eval\(|exec\('
                       r'|__import__|<script|curl\s|wget\s|Invoke-|IEX\b)', re.I)
META_B64 = re.compile(r'[A-Za-z0-9+/=]{400,}')

CIVITAI_BY_HASH = 'https://civitai.com/api/v1/model-versions/by-hash/'


def human(n):
    for u in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024:
            return f'{n:.1f}{u}'
        n /= 1024
    return f'{n:.1f}PB'


def norm(p):
    return os.path.normcase(os.path.abspath(p))


# ---------------------------------------------------------------- inventory
def walk(roots, skip_dirs, skipnames):
    skip = {norm(s) for s in skip_dirs}
    out, partial = [], []
    stack = list(roots)
    while stack:
        p = stack.pop()
        try:
            it = os.scandir(p)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    if e.is_dir(follow_symlinks=False):
                        if e.name.lower() in skipnames or norm(e.path) in skip:
                            continue
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        ext = os.path.splitext(e.name)[1].lower()
                        if ext in ALL_EXTS:
                            out.append(e.path)
                        elif PARTIAL_RX.search(e.name):
                            partial.append(e.path)
                except OSError:
                    continue
    return out, partial


# ---------------------------------------------------------------- safetensors
def check_safetensors(path, size, r):
    with open(path, 'rb') as f:
        head8 = f.read(8)
        if len(head8) < 8:
            r['flags'].append('too small to be safetensors')
            return None
        hlen = struct.unpack('<Q', head8)[0]
        if hlen > 100 * 1024 * 1024 or hlen + 8 > size:
            r['flags'].append(f'bad header length {hlen}')
            return None
        raw = f.read(hlen)
    try:
        hdr = json.loads(raw.decode('utf-8'))
    except Exception as ex:
        r['flags'].append(f'header is not valid JSON ({type(ex).__name__})')
        return None
    if not isinstance(hdr, dict):
        r['flags'].append('header is not a JSON object')
        return None
    meta = hdr.pop('__metadata__', None) or {}
    if not isinstance(meta, dict):
        r['flags'].append('__metadata__ is not a JSON object')
        meta = {}
    tensors, spans, dtypes = {}, [], {}
    for k, v in hdr.items():
        if not isinstance(v, dict) or not {'dtype', 'shape', 'data_offsets'} <= set(v):
            r['flags'].append(f'non-tensor header entry: {k[:60]}')
            continue
        try:
            dt, shape, (a, b) = v['dtype'], list(v['shape']), v['data_offsets']
            a, b = int(a), int(b)
        except Exception:
            r['flags'].append(f'malformed tensor entry: {k[:60]}')
            continue
        dtypes[dt] = dtypes.get(dt, 0) + 1
        if dt not in DTYPE_SIZE:
            r['flags'].append(f'unknown dtype {dt} in {k[:60]}')
        else:
            n = 1
            for s in shape:
                n *= s
            if int(n * DTYPE_SIZE[dt] + 0.999) != b - a:
                r['flags'].append(f'shape/dtype does not match byte span: {k[:60]}')
        spans.append((a, b, k))
        tensors[k] = v
    spans.sort()
    pos = 0
    for a, b, k in spans:
        if a != pos:
            r['flags'].append(f'{"overlap" if a < pos else "gap"} in data before {k[:60]}')
            break
        pos = b
    data_len = size - 8 - hlen
    if pos != data_len:
        if pos > data_len:
            r['flags'].append(f'INCOMPLETE/truncated: header needs {pos} data bytes, file has {data_len}')
        else:
            r['flags'].append(f'{data_len - pos} extra bytes after last tensor (hidden data?)')
    mtxt = json.dumps(meta, ensure_ascii=False) if meta else ''
    if mtxt:
        if META_CODE.search(mtxt):
            r['flags'].append('metadata contains code/shell-like text')
        for mk, mv in meta.items():
            if (isinstance(mv, str) and META_B64.search(mv)
                    and 'thumbnail' not in mk.lower() and 'cover' not in mk.lower()):
                r['notes'].append(f'long base64-like blob in metadata key {mk[:40]}')
        urls = META_URL.findall(mtxt)
        if urls:
            r['notes'].append(f'metadata has {len(urls)} URL(s)')
    src = [meta.get(k) for k in ('ss_sd_model_name', 'modelspec.architecture', 'ss_base_model_version',
                                 'modelspec.title', 'ss_output_name', 'format') if meta.get(k)]
    r['meta_source'] = '; '.join(str(s)[:60] for s in src)
    r['tensors'] = len(tensors)
    r['dtypes'] = ' '.join(f'{k}:{v}' for k, v in sorted(dtypes.items()))
    return (8 + hlen, tensors)


# ---------------------------------------------------------------- weight2shell weight scan
def deep_safetensors(path, base, tensors, r, huge_threshold=1e29, chunk_elems=8 << 20):
    import numpy as np
    sub_t, huge_t, nan_t = [], [], []
    tot_sub = tot_huge = tot_nan = tot_vals = 0
    with open(path, 'rb') as f:
        for name, v in tensors.items():
            dt = v['dtype']
            if dt not in ('BF16', 'F32', 'F16'):
                continue
            a, b = v['data_offsets']
            width = 4 if dt == 'F32' else 2
            n_sub = n_huge = n_nan = 0
            f.seek(base + a)
            remaining = (b - a) // width
            tot_vals += remaining
            while remaining > 0:
                take = min(remaining, chunk_elems)
                buf = f.read(take * width)
                if len(buf) < take * width:
                    buf = buf[:len(buf) // width * width]
                    remaining = 0
                if not buf:
                    break
                if dt in ('F32', 'BF16'):
                    if dt == 'F32':
                        u = np.frombuffer(buf, dtype='<u4')
                    else:  # bf16 is the top half of a float32
                        u = np.frombuffer(buf, dtype='<u2').astype(np.uint32) << 16
                    exp = (u >> 23) & 0xFF
                    man = u & 0x7FFFFF
                    n_sub += int(np.count_nonzero((exp == 0) & (man != 0)))
                    n_nan += int(np.count_nonzero(exp == 0xFF))
                    fv = np.abs(u.view(np.float32))
                    n_huge += int(np.count_nonzero((fv >= huge_threshold) & (exp != 0xFF)))
                else:  # F16: subnormals are ordinary here (< 6e-5); only NaN/Inf
                    u = np.frombuffer(buf, dtype='<u2')
                    n_nan += int(np.count_nonzero(((u >> 10) & 0x1F) == 0x1F))
                remaining -= take
            tot_sub += n_sub
            tot_huge += n_huge
            tot_nan += n_nan
            if n_sub >= 8:
                sub_t.append((name, n_sub))
            if n_huge:
                huge_t.append((name, n_huge))
            if n_nan:
                nan_t.append((name, n_nan))
    r['subnormals'] = tot_sub
    r['huge_values'] = tot_huge
    r['nan_inf'] = tot_nan
    r['deep_values'] = tot_vals
    if huge_t:
        r['flags'].append(f'W2S: values >= {huge_threshold:g} (amplifier pattern) in '
                          + ', '.join(f'{n[:50]}({c})' for n, c in huge_t[:5]))
    if sub_t:
        worst = sorted(sub_t, key=lambda x: -x[1])[:5]
        gate = [n for n, _ in sub_t if re.search(r'gate|mlp|ff|ffn', n, re.I)]
        msg = 'W2S: bf16/fp32 subnormal weights in ' + ', '.join(f'{n[:50]}({c})' for n, c in worst)
        if gate or tot_sub > 1000:
            r['flags'].append(msg)
        else:
            r['notes'].append(msg)
    if nan_t:
        r['flags'].append('NaN/Inf values in ' + ', '.join(f'{n[:50]}({c})' for n, c in nan_t[:5]))


# ---------------------------------------------------------------- pickle (never unpickled)
def pickle_globals(data):
    found, strings, memo = [], [], {}
    try:
        for op, arg, _pos in pickletools.genops(data):
            nm = op.name
            if nm in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE', 'BINUNICODE8',
                      'SHORT_BINSTRING', 'BINSTRING', 'STRING'):
                strings.append(arg if isinstance(arg, str) else str(arg))
            elif nm in ('BINPUT', 'LONG_BINPUT', 'PUT'):
                if strings:
                    memo[arg] = strings[-1]
            elif nm == 'MEMOIZE':
                if strings:
                    memo[len(memo)] = strings[-1]
            elif nm in ('BINGET', 'LONG_BINGET', 'GET'):
                if arg in memo:
                    strings.append(memo[arg])
            elif nm in ('GLOBAL', 'INST'):
                m, _, n = str(arg).partition(' ')
                found.append((m, n))
            elif nm == 'STACK_GLOBAL':
                found.append((strings[-2], strings[-1]) if len(strings) >= 2 else ('?', '?'))
            if nm == 'STOP':
                break
    except Exception as ex:
        found.append(('!parse-error', type(ex).__name__))
    return found


def classify_global(m, n):
    root = m.split('.')[0]
    if m == '!parse-error':
        return 'review'
    if root in DANGER_MODULES:
        return 'high'
    if root in ('builtins', '__builtin__') and n in DANGER_BUILTINS:
        return 'high'
    if (m, n) in SAFE_EXACT or m.startswith(SAFE_MODULE_PREFIXES):
        return 'ok'
    if m.startswith(LOW_MODULE_PREFIXES) or m == '?':
        return 'low'
    return 'review'


def check_pickle(path, size, r):
    with open(path, 'rb') as f:
        magic = f.read(4)
    streams = []
    if magic[:2] == b'PK':
        try:
            with zipfile.ZipFile(path) as z:
                for zi in z.infolist():
                    if zi.filename.endswith('.pkl') and zi.file_size < 512 * 1024 * 1024:
                        streams.append((zi.filename, z.read(zi)))
            r['container'] = 'zip(torch)'
        except Exception as ex:
            r['flags'].append(f'bad zip ({type(ex).__name__})')
            return
    elif magic[:1] == b'\x80':
        with open(path, 'rb') as f:
            data = f.read(min(size, 64 * 1024 * 1024))
        r['container'] = 'raw pickle/legacy torch'
        bio = io.BytesIO(data)  # legacy torch = several pickles back to back
        for i in range(5):
            start = bio.tell()
            if start >= len(data) or data[start:start + 1] != b'\x80':
                break
            try:
                for op, _arg, _pos in pickletools.genops(bio):
                    if op.name == 'STOP':
                        break
            except Exception:
                streams.append((f'pickle#{i}', data[start:]))
                break
            streams.append((f'pickle#{i}', data[start:bio.tell()]))
    else:
        r['container'] = 'not pickle (raw/other)'
        r['notes'].append('not a pickle or zip; cannot run code via pickle')
        return
    allg, bad = set(), []
    for _nm, data in streams:
        for m, n in pickle_globals(data):
            allg.add(f'{m}.{n}')
            c = classify_global(m, n)
            if c != 'ok':
                bad.append((c, f'{m}.{n}'))
    r['pickle_globals'] = ' '.join(sorted(allg))[:2000]
    hi = sorted({g for c, g in bad if c == 'high'})
    rv = sorted({g for c, g in bad if c == 'review'})
    if hi:
        r['flags'].append('HIGH: dangerous pickle imports: ' + ', '.join(hi))
    if rv:
        r['flags'].append('review: non-allowlisted pickle imports: ' + ', '.join(rv[:10]))
    lo = sorted({g.rsplit('.', 1)[0] for c, g in bad if c == 'low'})
    if lo:
        r['notes'].append('low: known ML library classes: ' + ', '.join(lo[:6]))
    r['notes'].append('pickle format: can run code if loaded with torch.load(weights_only=False)')


# ---------------------------------------------------------------- gguf
def check_gguf(path, size, r):
    with open(path, 'rb') as f:
        h = f.read(24)
    if len(h) < 24 or h[:4] != b'GGUF':
        r['flags'].append('missing GGUF magic')
        return
    ver, nt, nkv = struct.unpack('<IQQ', h[4:24])
    r['tensors'] = nt
    r['notes'].append(f'GGUF v{ver}, {nkv} metadata keys')
    if ver not in (1, 2, 3) or nt > 100000 or nkv > 100000:
        r['flags'].append('odd GGUF header values')


# ---------------------------------------------------------------- plugin / custom node code
NODE_PATTERNS = [
    ('torch.load without weights_only', re.compile(r'torch\.load\((?![^)]*weights_only\s*=\s*True)[^)]*\)')),
    ('trust_remote_code=True', re.compile(r'trust_remote_code\s*=\s*True')),
    ('pickle.load(s)', re.compile(r'\bpickle\.loads?\(|\bdill\.loads?\(|joblib\.load\(')),
    ('eval/exec', re.compile(r'(?<![\w.])(eval|exec)\s*\(')),
    ('subprocess/os.system', re.compile(r'subprocess\.|os\.system\(|os\.popen\(')),
    ('downloads at runtime', re.compile(r'requests\.get\(|urllib\.request|hf_hub_download|snapshot_download|wget')),
    ('pip install at runtime', re.compile(r'pip[\'"]?\s*,?\s*[\'"]?install|pip install')),
]


def scan_nodes(nodes_dir, out_csv):
    rows = []
    for d in sorted(os.listdir(nodes_dir)):
        p = os.path.join(nodes_dir, d)
        if not os.path.isdir(p) or d == '__pycache__':
            continue
        hits = {k: 0 for k, _ in NODE_PATTERNS}
        ex = {k: '' for k, _ in NODE_PATTERNS}
        files = 0
        for root, dirs, fs in os.walk(p):
            dirs[:] = [x for x in dirs if x.lower() not in SKIPNAMES and x.lower() != 'tests']
            for fn in fs:
                if not fn.endswith('.py'):
                    continue
                files += 1
                try:
                    with open(os.path.join(root, fn), encoding='utf-8', errors='ignore') as fh:
                        txt = fh.read()
                except OSError:
                    continue
                for k, rx in NODE_PATTERNS:
                    m = list(rx.finditer(txt))
                    if m:
                        hits[k] += len(m)
                        if not ex[k]:
                            ln = txt.count('\n', 0, m[0].start()) + 1
                            ex[k] = f'{os.path.relpath(os.path.join(root, fn), p)}:{ln}'
        url = ''
        try:
            with open(os.path.join(p, '.git', 'config'), encoding='utf-8', errors='ignore') as fh:
                mm = re.search(r'url\s*=\s*(\S+)', fh.read())
            url = mm.group(1) if mm else ''
        except OSError:
            pass
        row = {'node': d, 'py_files': files, 'git_remote': url}
        for k, _ in NODE_PATTERNS:
            row[k] = hits[k]
            row[k + ' (first)'] = ex[k]
        rows.append(row)
    if rows:
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


# ---------------------------------------------------------------- hashes
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_known_hashes(path):
    kg = {}
    with open(path, encoding='utf-8-sig') as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [x.strip() for x in line.split(',', 1)]
            if len(parts[0]) == 64 and re.fullmatch(r'[0-9a-fA-F]{64}', parts[0]):
                kg[parts[0].lower()] = parts[1] if len(parts) > 1 and parts[1] else 'known-hashes file'
    return kg


def civitai_lookup(sha, timeout=15):
    """NETWORK CALL. Only used with --civitai-lookup. Sends just the SHA256."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(CIVITAI_BY_HASH + sha,
                                 headers={'User-Agent': f'model-weight-scanner/{__version__}'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            d = json.loads(resp.read().decode('utf-8'))
        name = (d.get('model') or {}).get('name', '?')
        return f'Civitai match: {name} / {d.get("name", "?")} (model {d.get("modelId", "?")}, version {d.get("id", "?")})'
    except urllib.error.HTTPError as e:
        return 'Civitai: no match for this hash' if e.code == 404 else f'Civitai lookup failed (HTTP {e.code})'
    except Exception as e:
        return f'Civitai lookup failed ({type(e).__name__})'


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Read-only safety scanner for AI model files (Weight2Shell fingerprint, '
                    'safetensors header, pickle imports). Writes only to --out.')
    ap.add_argument('--roots', nargs='+', default=[], metavar='DIR', help='folders to scan (recursive)')
    ap.add_argument('--files', nargs='+', default=[], metavar='FILE', help='scan just these files')
    ap.add_argument('--out', required=True, metavar='DIR', help='folder for scan_summary.md and scan_results.csv')
    ap.add_argument('--skip', nargs='*', default=[], metavar='DIR', help='folders to leave out')
    ap.add_argument('--no-deep', action='store_true', help='skip the full weight scan (header/pickle checks only)')
    ap.add_argument('--deep-max-gb', type=float, default=1e9, help='skip the weight scan on files bigger than this')
    ap.add_argument('--huge-threshold', type=float, default=1e29,
                    help='flag values at or above this size (default 1e29; normal weights stay far below 1e3)')
    ap.add_argument('--nodes', metavar='DIR', help='plugin / custom-node folder to audit for risky code')
    ap.add_argument('--known-hashes', metavar='CSV', help='your trusted hashes, one "sha256,source" per line')
    ap.add_argument('--hash-all', action='store_true', help='SHA256 every scanned file')
    ap.add_argument('--hash-flagged', action='store_true', help='SHA256 flagged files only')
    ap.add_argument('--civitai-lookup', action='store_true',
                    help='NETWORK: look up each file\'s SHA256 on civitai.com (off by default)')
    ap.add_argument('--include-game-dirs', action='store_true', help='also walk big game folders (steamapps etc.)')
    ap.add_argument('--recent-minutes', type=float, default=3, help='skip files changed this recently (default 3)')
    ap.add_argument('--version', action='version', version=__version__)
    a = ap.parse_args(argv)

    if not a.roots and not a.files:
        ap.error('nothing to scan: give --roots and/or --files')
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    have_np = False
    if not a.no_deep and not os.environ.get('W2S_DISABLE_NUMPY'):
        try:
            import numpy  # noqa: F401
            have_np = True
        except ImportError:
            pass
    if not a.no_deep and not have_np:
        print('note: numpy not found, so the Weight2Shell weight scan is OFF. '
              'Header and pickle checks still run. Install numpy for the full scan.')

    skipnames = SKIPNAMES if a.include_game_dirs else SKIPNAMES | GAME_SKIP
    files, partial = walk(a.roots, a.skip + [a.out], skipnames) if a.roots else ([], [])
    missing = [f for f in a.files if not os.path.isfile(f)]
    for m in missing:
        print(f'warning: not a file, skipped: {m}')
    files += [f for f in a.files if os.path.isfile(f)]
    files = sorted(set(files))
    if not files:
        ap.error('no model files found')

    hash_paths = {norm(f) for f in a.files}
    want_hash_all = a.hash_all or a.known_hashes or a.civitai_lookup

    rows = []
    now = time.time()
    for i, p in enumerate(files):
        ext = os.path.splitext(p)[1].lower()
        r = {'path': p, 'ext': ext, 'bytes': 0, 'modified': '', 'status': 'ok', 'flags': [], 'notes': [],
             'tensors': '', 'dtypes': '', 'meta_source': '', 'container': '', 'pickle_globals': '',
             'subnormals': '', 'huge_values': '', 'nan_inf': '', 'deep_values': '', 'sha256': '', 'autov2': ''}
        try:
            st = os.stat(p)
            r['bytes'] = st.st_size
            r['modified'] = time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))
            if now - st.st_mtime < a.recent_minutes * 60:
                r['status'] = 'skipped-recent'
                r['notes'].append('changed in the last few minutes (maybe still downloading)')
                rows.append(r)
                continue
            if ext in EXTS_ST:
                res = check_safetensors(p, st.st_size, r)
                if (res and have_np and st.st_size <= a.deep_max_gb * 2 ** 30
                        and not any('INCOMPLETE' in x for x in r['flags'])):
                    deep_safetensors(p, res[0], res[1], r, a.huge_threshold)
            elif ext in EXTS_PK:
                check_pickle(p, st.st_size, r)
            elif ext == '.gguf':
                check_gguf(p, st.st_size, r)
            else:
                r['notes'].append('onnx: listed only')
        except PermissionError:
            r['status'] = 'no-access'
        except Exception as ex:
            r['flags'].append(f'scan error {type(ex).__name__}: {str(ex)[:80]}')
        if r['flags'] and r['status'] == 'ok':
            r['status'] = 'HIGH' if any(x.startswith(('HIGH', 'W2S')) for x in r['flags']) else 'review'
        rows.append(r)
        if (i + 1) % 200 == 0:
            print(f'  {i + 1}/{len(files)} files, {time.time() - t0:.0f}s', flush=True)

    kg = load_known_hashes(a.known_hashes) if a.known_hashes and os.path.exists(a.known_hashes) else {}
    if a.known_hashes and not os.path.exists(a.known_hashes):
        print(f'warning: known-hashes file not found: {a.known_hashes}')
    for r in rows:
        if r['status'] in ('skipped-recent', 'no-access'):
            continue
        if not (want_hash_all or norm(r['path']) in hash_paths
                or (a.hash_flagged and r['status'] in ('HIGH', 'review'))):
            continue
        try:
            r['sha256'] = sha256(r['path'])
            r['autov2'] = r['sha256'][:10].upper()
        except Exception as ex:
            r['notes'].append(f'hash failed {type(ex).__name__}')
            continue
        if r['sha256'] in kg:
            r['notes'].append('SHA256 matches trusted source: ' + kg[r['sha256']])
            # a hash match proves it is the same file, not that the file is clean,
            # so flagged files stay flagged
            if r['status'] == 'ok':
                r['status'] = 'hash-match'
        if a.civitai_lookup:
            r['notes'].append(civitai_lookup(r['sha256']))
            time.sleep(0.5)

    fields = list(rows[0].keys())
    with open(os.path.join(a.out, 'scan_results.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            rr = dict(r)
            rr['flags'] = ' | '.join(r['flags'])
            rr['notes'] = ' | '.join(r['notes'])
            w.writerow(rr)
    node_rows = (scan_nodes(a.nodes, os.path.join(a.out, 'custom_nodes_audit.csv'))
                 if a.nodes and os.path.isdir(a.nodes) else [])

    by = {}
    for r in rows:
        k = by.setdefault(r['ext'], [0, 0])
        k[0] += 1
        k[1] += r['bytes']
    lines = [f'# Model file scan  {time.strftime("%Y-%m-%d %H:%M")}', '',
             f'Scanner version: {__version__}',
             f'Scanned: {", ".join(a.roots + a.files)}',
             f'Weight2Shell weight scan: {"on" if have_np else "off"}',
             f'Civitai lookup (network): {"on" if a.civitai_lookup else "off"}',
             f'Run time: {time.time() - t0:.0f}s', '', '## Files by type', '',
             '| type | count | size |', '|---|---|---|']
    for e, (c, s) in sorted(by.items(), key=lambda x: -x[1][1]):
        lines.append(f'| {e} | {c} | {human(s)} |')
    tot = sum(r['bytes'] for r in rows)
    lines += [f'| **total** | {len(rows)} | {human(tot)} |', '']
    st = {}
    for r in rows:
        st[r['status']] = st.get(r['status'], 0) + 1
    lines += ['## Status counts', ''] + [f'- {k}: {v}' for k, v in sorted(st.items())] + ['']
    if partial:
        lines += ['## Partial downloads skipped', ''] + [f'- {p}' for p in partial] + ['']
    lines += ['## Flagged files', '']
    fl = [r for r in rows if r['status'] in ('HIGH', 'review')]
    if not fl:
        lines.append('None.')
    for r in fl:
        lines.append(f'- **{r["status"]}** `{r["path"]}` ({human(r["bytes"])}): ' + ' | '.join(r['flags'])[:600])
    if node_rows:
        lines += ['', '## Plugin / custom-node code (counts of risky patterns)', '']
        keys = [k for k, _ in NODE_PATTERNS]
        lines.append('| node | ' + ' | '.join(keys) + ' |')
        lines.append('|---' * (len(keys) + 1) + '|')
        for n in node_rows:
            lines.append(f'| {n["node"]} | ' + ' | '.join(str(n[k]) for k in keys) + ' |')
    lines += ['', 'Not a guarantee: a clean result means none of the known warning signs were found.']
    with open(os.path.join(a.out, 'scan_summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    n_high = sum(1 for r in rows if r['status'] == 'HIGH')
    n_rev = sum(1 for r in rows if r['status'] == 'review')
    print(f'done: {len(rows)} files, {human(tot)}, HIGH {n_high}, review {n_rev}, {time.time() - t0:.0f}s')
    for r in fl:
        print(f'  {r["status"]}: {r["path"]}')
        for x in r['flags'][:3]:
            print(f'      - {x[:200]}')
    print(f'details: {os.path.join(a.out, "scan_summary.md")}')
    return 2 if n_high else (1 if n_rev else 0)


if __name__ == '__main__':
    sys.exit(main())
