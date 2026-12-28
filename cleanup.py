"""Post-OCR cleanup for Tesseract output on handwritten pages.

Works on the tokens of one visual line at a time, so the layout step can
still place every (corrected) word in its table column.

Rules, applied in order to each token:
1. Numbers  - letters that look like digits are converted, but only where a
              number is expected: the token already has a digit, or the next
              token is a unit (kg, cm, %, ...).  "$.2" -> "5.2", "|S cm" -> "15 cm".
2. Glyphs   - fixed OCR confusions: "kq" -> "kg", "¢" -> "s", "[" / "|" inside a
              word -> "l".
3. Spelling - unknown words are corrected towards a vocabulary built from the
              documents themselves (high-confidence words, names seen twice),
              then towards an English dictionary.

No ground-truth data is used: the vocabulary comes only from the OCR output.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from spellchecker import SpellChecker

# Characters Tesseract confuses with digits in handwriting.
DIGIT_LOOKALIKES = {
    "O": "0", "o": "0",
    "l": "1", "I": "1", "|": "1", "f": "1",
    "Z": "2", "z": "2",
    "Y": "4",
    "S": "5", "s": "5", "$": "5",
    "B": "8",
}
UNITS = {"kg", "kq", "g", "cm", "mm", "m", "%", "degrees", "am", "pm"}
# Fixed confusions inside words (letters on both sides or at the end).
GLYPH_FIXES = {"¢": "s", "[": "l", "|": "l"}
_LETTER_L = re.compile(r"(?<=[A-Za-z])[\[|]|[\[|](?=[A-Za-z]{2})")
WORD_FIXES = {"kq": "kg"}

# Leading/trailing punctuation. "|" is kept in the core: it is often a misread "1" or "l".
_EDGE_PUNCT = re.compile(r"^([^\w$|]*)(.*?)([^\w%|]*)$")

TRUST_CONF = 90          # Tesseract confidence above which a word is never respell-corrected
RARE_FREQ = 5e-8         # dictionary words this rare are only accepted as fixes for long words
COMMON_FREQ = 1e-3       # both halves must be this common to split a merged word ("forthe")


def _split_punct(token: str) -> tuple[str, str, str]:
    """'(word),' -> ('(', 'word', '),')"""
    m = _EDGE_PUNCT.match(token)
    return m.group(1), m.group(2), m.group(3)


def _match_case(original: str, new: str) -> str:
    if len(original) > 1 and original.isupper():
        return new.upper()
    if original[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def build_vocab(tokens: Iterable[tuple[str, float]], spell: SpellChecker | None = None,
                min_conf: float = 85) -> Counter:
    """Domain vocabulary from the OCR output itself.

    A word is trusted if Tesseract was confident about it AND it is either a
    dictionary word or appears at least twice (names like "Priya", "Morgan").
    """
    spell = spell or SpellChecker()
    seen: Counter = Counter()
    for text, conf in tokens:
        _, core, _ = _split_punct(text)
        if conf >= min_conf and len(core) >= 2 and core.isalpha():
            seen[core.lower()] += 1
    return Counter({w: n for w, n in seen.items() if n >= 2 or w in spell})


class OcrCleaner:
    def __init__(self, vocab: Counter | None = None, spell: SpellChecker | None = None):
        self.spell = spell or SpellChecker()
        self.vocab = vocab or Counter()
        self.corrections: list[tuple[str, str]] = []

    # -- public -------------------------------------------------------------

    def clean_line(self, tokens: list[str], confs: list[float] | None = None) -> list[str]:
        """Clean the tokens of one line (in reading order). Returns a list of the same length.

        `confs` are Tesseract word confidences (0-100); confident words are not respelled."""
        confs = confs if confs is not None else [0.0] * len(tokens)
        out = []
        for i, (tok, conf) in enumerate(zip(tokens, confs)):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            new = self.clean_token(tok, nxt, conf)
            if new != tok:
                self.corrections.append((tok, new))
            out.append(new)
        return out

    def clean_token(self, token: str, next_token: str = "", conf: float = 0.0) -> str:
        number = self._fix_number(token, next_token)
        if number is not None:
            return number
        pre, core, post = _split_punct(self._fix_glyphs(token))
        if not core:
            return token
        core = WORD_FIXES.get(core, core)
        if conf < TRUST_CONF:
            core = self._fix_spelling(core)
        return pre + core + post

    # -- rules --------------------------------------------------------------

    def _fix_number(self, token: str, next_token: str) -> str | None:
        """Return the token as a number if it looks like a misread number, else None."""
        pre, core, post = _split_punct(token)
        money = core.startswith("$") and len(core) > 1 and core[1].isdigit()
        body = core[1:] if money else core
        if not body:
            return None
        allowed = set("0123456789.,") | set(DIGIT_LOOKALIKES)
        if not set(body) <= allowed:
            return None
        if body.replace(".", "").replace(",", "").isdigit():
            return None  # already a clean number
        has_digit = any(c.isdigit() for c in body)
        next_core = _split_punct(next_token)[1].lower() if next_token else ""
        before_unit = next_core in UNITS or next_token == "%"
        if not (has_digit or before_unit):
            return None
        fixed = "".join(DIGIT_LOOKALIKES.get(c, c) for c in body)
        return pre + ("$" if money else "") + fixed + post

    @staticmethod
    def _fix_glyphs(token: str) -> str:
        """Fix symbols misread inside words: "i¢" -> "is", "Too[" -> "Tool"."""
        if sum(c.isalpha() for c in token) < 1:
            return token
        token = token.replace("¢", GLYPH_FIXES["¢"])
        # "[" / "|" only when touching a letter, so "(see [1])" stays intact.
        return _LETTER_L.sub("l", token)

    def _known(self, word: str) -> bool:
        return word in self.vocab or word in self.spell

    def _fix_spelling(self, core: str) -> str:
        letters = sum(c.isalpha() for c in core)
        if len(core) < 4 or letters < len(core) - 1:
            return core  # too short to fix safely, or not a word (numbers, codes)
        low = core.lower()
        if self._known(low):
            return core

        # 1. Domain words one edit away ("priys" -> "priya", "nuly" -> "july").
        best = self._closest_in_vocab(low, max_dist=1)
        if best:
            return _match_case(core, best)

        # Capitalised words are often names or line starts: never replace them with
        # a random dictionary word ("Witeon" must not become "Wigeon").
        if not core[:1].isupper():
            # 2. Two very common words written together ("forthe" -> "for the").
            split = self._split_merged(low)
            if split:
                return split
            # 3. Dictionary words one edit away, most frequent first ("wilcome" -> "welcome").
            freq = self.spell.word_usage_frequency
            cands = [w for w in self.spell.known(self.spell.edit_distance_1(low))
                     if freq(w) > RARE_FREQ or len(low) >= 7]
            if cands:
                return max(cands, key=freq)

        # 4. Domain words two edits away, longer words only ("epume" -> "pump", "Oprit" -> "April").
        if len(low) >= 5:
            best = self._closest_in_vocab(low, max_dist=2, max_len_diff=1)
            if best:
                return _match_case(core, best)
        return core

    def _split_merged(self, word: str) -> str | None:
        freq = self.spell.word_usage_frequency
        splits = [(min(freq(word[:i]), freq(word[i:])), word[:i], word[i:])
                  for i in range(2, len(word) - 1)]
        splits = [s for s in splits if s[0] >= COMMON_FREQ]
        if not splits:
            return None
        _, a, b = max(splits)
        return f"{a} {b}"

    def _closest_in_vocab(self, word: str, max_dist: int, max_len_diff: int | None = None) -> str | None:
        max_len_diff = max_dist if max_len_diff is None else max_len_diff
        scored = [(levenshtein(word, v), -n, v) for v, n in self.vocab.items()
                  if abs(len(v) - len(word)) <= max_len_diff]
        scored = [s for s in scored if s[0] <= max_dist]
        return min(scored)[2] if scored else None


def join_tokens(tokens: Iterable[str]) -> str:
    """Join words with spaces, attaching a lone '%' to the number before it ("44 %" -> "44%")."""
    out = ""
    for t in tokens:
        if not t:
            continue
        out += t if (t == "%" and out) else (" " + t if out else t)
    return out
