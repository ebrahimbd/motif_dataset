"""Count CLIP tokens using the installed CLIP vocabulary."""
import functools
import gzip
import html
import re
from importlib.util import find_spec
from pathlib import Path

CONTEXT = 77
UNCURL = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
PATTERN = re.compile(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\s\w]|_)+",
                     re.IGNORECASE)


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


@functools.lru_cache(1)
def _ranks():
    clip = find_spec("clip")
    if clip is None or clip.origin is None:
        raise ImportError("Install the captioning extra to use the CLIP vocabulary.")
    vocabulary = Path(clip.origin).with_name("bpe_simple_vocab_16e6.txt.gz")
    with vocabulary.open("rb") as compressed, gzip.GzipFile(fileobj=compressed) as raw:
        merges = raw.read().decode("utf-8").split("\n")[1:49152 - 256 - 2 + 1]
    return {tuple(m.split()): i for i, m in enumerate(merges)}


_byte_encoder = bytes_to_unicode()


@functools.lru_cache(10000)
def bpe(token):
    ranks = _ranks()
    word = tuple(token[:-1]) + (token[-1] + "</w>",)
    while len(word) > 1:
        pairs = {(a, b) for a, b in zip(word, word[1:])}
        best = min(pairs, key=lambda p: ranks.get(p, float("inf")))
        if best not in ranks:
            break
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        word = tuple(out)
    return word


def tokenize(text):
    """BPE tokens of text (without start/end tokens)."""
    text = html.unescape(html.unescape(text)).translate(UNCURL)
    text = re.sub(r"\s+", " ", text).strip().lower()
    out = []
    for piece in PATTERN.findall(text):
        out += bpe("".join(_byte_encoder[b] for b in piece.encode("utf-8")))
    return out


def count(text):
    """CLIP token count including the start and end tokens."""
    return len(tokenize(text)) + 2
