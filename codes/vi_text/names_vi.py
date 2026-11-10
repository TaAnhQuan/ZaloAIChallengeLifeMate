"""Match a (possibly misheard) spoken name against a closed list of candidates.

ASR hears sounds, not spellings: "chiếc tán" for "chú Tám", "anh Lâm" for "anh Long". The match works on syllables:
tones and diacritics are ignored; initial consonants that sound alike are merged (ch/tr, s/x, d/gi/r, c/k/q, ng/ngh,
g/gh) or cost little (l/n); final consonants fall in confusable groups (m/n/ng/nh and c/ch/t/p); kinship terms are
interchangeable inside their group (mẹ/má/u/bầm/mạ, bố/ba/cha/tía) and cheap to drop (chú, cô, bác, dì, anh, chị, ...).
`match_entity` returns the ranked candidates, whether the top two are too close to call, and a recommendation:
use_top (confident), ask (plausible but unsure) or none. The candidate list comes from the caller (tool results).
Pure functions, deterministic. Thresholds are defaults to be tuned on development data, never on validation.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

KIN_GROUPS = {"mẹ": "mom", "má": "mom", "u": "mom", "bầm": "mom", "mạ": "mom",
              "bố": "dad", "ba": "dad", "cha": "dad", "tía": "dad"}
TITLES = set(KIN_GROUPS) | {"chú", "cô", "bác", "dì", "anh", "chị", "em", "ông", "bà", "cậu", "mợ", "thím", "dượng", "sếp"}

_INITIAL_CLASS = {"c": "k", "k": "k", "q": "k", "ngh": "ng", "ng": "ng", "g": "g", "gh": "g", "tr": "ch", "ch": "ch",
                  "x": "s", "s": "s", "d": "z", "gi": "z", "r": "z"}
_NEAR_INITIALS = [{"l", "n"}]
_NASAL = {"m", "n", "ng", "nh"}
_STOP = {"c", "ch", "t", "p"}
_SYLLABLE = re.compile(r"^(ngh|ng|nh|ch|th|tr|ph|kh|gh|gi|qu|dd|[bcdghklmnpqrstvxz])?([aeiouy]+)(ng|nh|ch|c|m|n|p|t)?$")
W_INITIAL, W_NUCLEUS, W_FINAL = 0.3, 0.4, 0.3
TITLE_DELETE_COST = 0.25


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower().replace("đ", "dd")
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z\s]", " ", text)


def syllables(text: str) -> list[str]:
    """Lower-case NFC syllables with punctuation removed (accents kept)."""
    return re.sub(r"[^\w\s]|_|\d", " ", unicodedata.normalize("NFC", text or "").lower()).split()


def _parts(syllable: str) -> tuple[str, str, str]:
    plain = _plain(syllable).strip()
    m = _SYLLABLE.match(plain)
    return (m.group(1) or "", m.group(2), m.group(3) or "") if m else ("", plain, "")


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _initial_cost(a: str, b: str) -> float:
    a, b = _INITIAL_CLASS.get(a, a), _INITIAL_CLASS.get(b, b)
    if a == b:
        return 0.0
    if any(a in group and b in group for group in _NEAR_INITIALS):
        return 0.4
    return 1.0


def _final_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if not a or not b:
        return 0.8
    if (a in _NASAL and b in _NASAL) or (a in _STOP and b in _STOP):
        return 0.3
    return 1.0


def syllable_distance(a: str, b: str) -> float:
    """0 (same sound) .. 1 (nothing in common) between two accented syllables."""
    if a == b:
        return 0.0
    ka, kb = KIN_GROUPS.get(a), KIN_GROUPS.get(b)
    if ka and kb:
        return 0.0 if ka == kb else 0.6
    ia, na, fa = _parts(a)
    ib, nb, fb = _parts(b)
    nucleus = _lev(na, nb) / max(len(na), len(nb), 1)
    return W_INITIAL * _initial_cost(ia, ib) + W_NUCLEUS * nucleus + W_FINAL * _final_cost(fa, fb)


def name_distance(query: list[str], candidate: list[str]) -> float:
    """Syllable-wise edit distance; dropping a title costs little, any other insertion or deletion costs 1."""
    def drop(s):
        return TITLE_DELETE_COST if s in TITLES else 1.0
    prev = [0.0]
    for c in candidate:
        prev.append(prev[-1] + drop(c))
    for q in query:
        cur = [prev[0] + drop(q)]
        for j, c in enumerate(candidate, 1):
            cur.append(min(prev[j] + drop(q), cur[j - 1] + drop(c), prev[j - 1] + syllable_distance(q, c)))
        prev = cur
    return prev[-1]


def similarity(query: str, candidate: str) -> float:
    q, c = syllables(query), syllables(candidate)
    if not q or not c:
        return 0.0
    return max(0.0, 1.0 - name_distance(q, c) / max(len(q), len(c)))


@dataclass(frozen=True)
class Match:
    candidate: str
    score: float


@dataclass
class MatchResult:
    ranked: list[Match] = field(default_factory=list)
    ambiguous: bool = False
    recommendation: str = "none"                    # use_top | ask | none

    @property
    def top(self) -> Match | None:
        return self.ranked[0] if self.ranked else None


def match_entity(query: str, candidates, *, hi: float = 0.72, lo: float = 0.5, margin: float = 0.08) -> MatchResult:
    """Rank `candidates` (display names) by how well they sound like `query`."""
    ranked = sorted((Match(c, similarity(query, c)) for c in dict.fromkeys(candidates)),
                    key=lambda m: (-m.score, m.candidate))
    if not ranked or ranked[0].score < lo:
        return MatchResult(ranked, False, "none")
    ambiguous = len(ranked) > 1 and ranked[0].score - ranked[1].score < margin
    if ranked[0].score >= hi and not ambiguous:
        return MatchResult(ranked, False, "use_top")
    return MatchResult(ranked, ambiguous, "ask")
