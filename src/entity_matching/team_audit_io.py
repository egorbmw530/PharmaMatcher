"""Read-only data discovery helpers. Never import or execute teammate code."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import unicodedata
from urllib.parse import urlsplit
import zipfile
import zlib

MAX_MEMBER = 250_000_000
MAX_ARCHIVE_TOTAL = 1_000_000_000
MAGIC = bytes.fromhex('4d45490c0b0a0b0e')


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(65536), b''):
            h.update(b)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).casefold().split())


def script_flags(text):
    patterns = dict(latin=r'[A-Za-z]', cyrillic=r'[\u0400-\u04ff]', hiragana=r'[\u3040-\u309f]',
                    katakana=r'[\u30a0-\u30ff\uff66-\uff9d]', han=r'[\u4e00-\u9fff]')
    return [k for k, rx in patterns.items() if re.search(rx, str(text))]


def walk_strings(value, path='$'):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from walk_strings(v, path + '.' + str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from walk_strings(v, path + f'[{i}]')


def urls(text):
    return sorted(set(x.rstrip('.,;)]}，。') for x in re.findall(r'https?://[^\s<>"\x27]+', text)))


def decode_text(blob):
    for encoding in ('utf-8-sig', 'utf-16', 'cp932', 'gb18030', 'cp1251'):
        try:
            result = blob.decode(encoding)
            if '\x00' not in result:
                return result, encoding
        except UnicodeError:
            continue
    raise ValueError('Unrecognized text encoding')


def csv_rows(blob):
    text, encoding = decode_text(blob)
    sample = text[:50000]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=',;\t').delimiter
    except csv.Error:
        delimiter = max(',;\t', key=sample.count)
    return list(csv.reader(io.StringIO(text), delimiter=delimiter)), encoding, delimiter


def header_row(rows):
    rx = re.compile(r'(molecule|preferred|synonym|trial|source_url|МНН|наименован|молекул|препарат|регистрацион|код|синоним|параметр|entry_id|classification)', re.I)
    scored = []
    for i, row in enumerate(rows[:20]):
        score = sum(bool(rx.search(str(v or ''))) for v in row)
        scored.append((score, sum(v not in (None, '') for v in row), -i, i))
    best = max(scored) if scored else (0, 0, 0, 0)
    return best[3] if best[0] >= 1 else 0


def safe_zip_members(z):
    infos = z.infolist()
    if sum(m.file_size for m in infos) > MAX_ARCHIVE_TOTAL:
        raise ValueError('Archive decompression budget exceeded')
    for m in infos:
        parts = m.filename.replace('\\', '/').split('/')
        if m.file_size > MAX_MEMBER or '..' in parts or m.filename.startswith(('/', '\\')) or m.flag_bits & 1:
            raise ValueError('Unsafe/encrypted/oversized member: ' + m.filename)
        if not m.is_dir():
            yield m


def carchive_entries(path):
    """Static PyInstaller TOC, per documented cookie/TOC structs; no marshal/exec.

    Only non-code data is decompressed for inspection. Python modules/PYZ/DLLs
    remain opaque inventory entries. Native loader is never started.
    """
    blob = Path(path).read_bytes()
    at = blob.rfind(MAGIC)
    if at < 0:
        return [], {}
    cookie_size = struct.calcsize('!8sIIII64s')
    magic, package_size, toc_offset, toc_size, version, lib = struct.unpack_from('!8sIIII64s', blob, at)
    start = at + cookie_size - package_size
    if start < 0 or toc_size > MAX_MEMBER or start + toc_offset + toc_size > at:
        raise ValueError('Invalid PyInstaller bounds')
    toc = memoryview(blob)[start + toc_offset:start + toc_offset + toc_size]
    pos, entries, content, total = 0, [], {}, 0
    while pos < len(toc):
        size, offset, compressed, expanded, flag, kind = struct.unpack_from('!IIIIBc', toc, pos)
        if size < 18 or pos + size > len(toc) or start + offset + compressed > at:
            raise ValueError('Invalid PyInstaller entry')
        name = bytes(toc[pos + 18:pos + size]).rstrip(b'\0').decode('utf-8')
        pos += size
        kind = kind.decode('ascii')
        entry = dict(name=name, typecode=kind, compressed_bytes=compressed, bytes=expanded)
        entries.append(entry)
        if kind in {'x','b'} and Path(name).suffix.lower() in {'.json', '.csv', '.xlsx', '.xml', '.txt', '.md', '.yaml', '.html'}:
            total += expanded
            if expanded > MAX_MEMBER or total > MAX_ARCHIVE_TOTAL:
                raise ValueError('Embedded data budget exceeded')
            raw = bytes(blob[start + offset:start + offset + compressed])
            if flag:
                d = zlib.decompressobj()
                raw = d.decompress(raw, expanded + 1)
            if len(raw) != expanded:
                raise ValueError('Embedded length mismatch')
            entry['sha256'] = hashlib.sha256(raw).hexdigest()
            content[name] = raw
    return entries, content


def kegg_xrefs(row):
    """KEGG PubChem links here are Substance SIDs. Never invent CIDs."""
    ids = dict(KEGG_DRUG=[row['entry_id']], CAS=[], PubChem_SID=[], PubChem_CID=[], ChEMBL=[], InChIKey=[])
    text = row.get('db_links', '')
    ids['CAS'] = sorted(set(re.findall(r'\b\d{2,7}-\d{2}-\d\b', text)))
    ids['ChEBI'] = sorted(set(re.findall(r'ChEBI:\s*(?:CHEBI:)?(\d+)',text)))
    ids['ChEMBL'] = sorted(set(re.findall(r'\bCHEMBL\d+\b',text)))
    ids['KEGG_COMPOUND_identical_claim'] = sorted(set(re.findall(r'Same as:\s*(C\d{5})',row.get('remark',''))))
    html = row.get('dblinks_w_link', '')
    for url in re.findall(r'href=["\x27]([^"\x27]+)', html):
        if 'pubchem.ncbi.nlm.nih.gov' in url:
            m = re.search(r'/(substance|compound)/(\d+)', url)
            if m:
                ids['PubChem_SID' if m[1] == 'substance' else 'PubChem_CID'].append(m[2])
    if 'PubChem:' in text and not ids['PubChem_SID'] and not ids['PubChem_CID']:
        ids['PubChem_namespace_unresolved'] = re.findall(r'PubChem:\s*([\d ]+)', text)
    return ids


def kegg_aliases(text):
    """Split source alias lines; remove ONLY terminal nomenclature citations."""
    for raw in re.split(r';\s*\n|\r?\n', text):
        raw = raw.strip().rstrip(';').strip()
        if not raw:
            continue
        alias, annotation = raw, None
        match = re.search(r'\s*\(([^()]+)\)$', raw)
        if match and re.fullmatch(r'(?:JAN|USAN|INN|BAN|USP|NF|JP\d+|USP/NF|JAN\*|TN)[A-Za-z0-9 /*,-]*', match[1]):
            annotation = match[1]
            alias = raw[:match.start()].strip()
        flags = script_flags(alias)
        # Han alone is ambiguous between JA and ZH. Never infer Chinese from
        # Japanese kanji or classify all Latin pinyin as English INN.
        if 'katakana' in flags or 'hiragana' in flags:
            language = 'ja'
        elif 'han' in flags:
            language = 'ja' if annotation else 'han_language_unresolved'
        elif 'cyrillic' in flags:
            language = 'ru'
        elif re.search(r'[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]', alias):
            language = 'romanization_unresolved'
        elif 'latin' in flags:
            language = 'en_reference_convention'
        else:
            language = 'unknown'
        yield dict(original_name=raw, name=alias, annotation=annotation, language=language, scripts=flags)


def kegg_molecular_scope(row):
    kind = row.get('classification', '').casefold()
    if 'mixture' in kind or 'formula' in kind:
        return 'combination_or_formula'
    if 'crude' in kind:
        return 'crude_or_herbal'
    if row.get('component', '').strip():
        return 'component_relation_requires_review'
    if row.get('formula', '').strip() or row.get('sequence', '').strip():
        return 'single_substance_source_record'
    return 'scope_unresolved'
