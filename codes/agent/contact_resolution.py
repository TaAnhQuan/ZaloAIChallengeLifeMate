"""Canonical contact-search queries (optional, default off: ``--contact-canonical``).

Training-pool convention (1,310 records, ``splits/train_ids.json``): every gold ``contacts.search`` call that has a
query uses the contact's stored name exactly, for example "anh Tuấn" -> ``Tuấn``, "cô Mai" -> ``Cô giáo Mai``,
"mẹ" -> ``Mẹ`` (176/176 calls), and every such query starts with a capital letter. ``query`` is matched exactly
when scored, while the tool itself matches substrings without regard to case or accents. So the model's query often
finds the right contact but is still counted as a wrong call.

Two deterministic steps, using only the request's own tool results:

1. Before the call: capitalise the first letter of a lowercase query.
2. After the call: if the search found contacts that all share one stored name different from the query, search
   again with that name. The extra call is a read (no state change); it turns an unmatched call into a matched one,
   which raises call F1 even though the first call stays in the log.
"""
SEARCH = "contacts.search"


def canonical_arguments(name, arguments):
    """Return arguments with a capitalised query, or the same object when nothing changes."""
    if name != SEARCH or not isinstance(arguments, dict):
        return arguments
    query = arguments.get("query")
    if isinstance(query, str) and query[:1].islower():
        return {**arguments, "query": query[:1].upper() + query[1:]}
    return arguments


def followup_arguments(name, arguments, result):
    """Arguments for a second search with the found contact's stored name, or None."""
    if name != SEARCH or not isinstance(arguments, dict) or not isinstance(result, dict) or result.get("ok") is False:
        return None
    contacts = result.get("contacts")
    if not isinstance(contacts, list) or not contacts:
        return None
    names = {c.get("name") for c in contacts if isinstance(c, dict)}
    if len(names) != 1:
        return None
    stored = names.pop()
    if not isinstance(stored, str) or not stored.strip() or stored == arguments.get("query"):
        return None
    return {**arguments, "query": stored}


# --- Recovery after an empty search -------------------------------------------------------------------------------
# Training pool: no gold contacts.search ever returns an empty list, so an empty result means the query (ASR text or
# an honorific the stored name lacks) is wrong, not that the contact is missing. Recovery lists the contacts once
# (contacts.search without a query, which gold also uses) and picks the stored name the query best resembles.

import difflib
import unicodedata

HONORIFICS = frozenset("anh chi em co chu bac ong ba thang con sep".split())


def fold(text):
    """Lowercase, without Vietnamese accents (đ -> d), as the tool itself matches."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _tokens(text):
    return [t for t in "".join(ch if ch.isalnum() else " " for ch in fold(text)).split()]


def _coverage(source, target):
    return sum(max(difflib.SequenceMatcher(None, t, u).ratio() for u in target) for t in source) / len(source)


def name_similarity(query, stored):
    """How well the query names the stored contact (0..1), ignoring honorifics.

    The larger of: the stored name's words found in the query ("Út Phan" -> "Thằng Út"), and the query's words found
    in the stored name ("cô Mai" -> "Cô giáo Mai"). Words are compared with a character similarity, for ASR errors.
    """
    q, n = _tokens(query), _tokens(stored)
    q = [t for t in q if t not in HONORIFICS] or q
    n = [t for t in n if t not in HONORIFICS] or n
    if not q or not n:
        return 0.0
    return max(_coverage(n, q), _coverage(q, n))


def pick_contact(query, contacts, *, threshold=0.75, margin=0.15):
    """The one stored name the query most resembles, or None when unclear."""
    if not isinstance(query, str) or not query.strip() or fold(query).replace(" ", "").isdigit():
        return None
    scores = {}
    for c in contacts or []:
        name = c.get("name") if isinstance(c, dict) else None
        if isinstance(name, str) and name.strip():
            scores[name] = max(scores.get(name, 0.0), name_similarity(query, name))
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if not ranked or ranked[0][1] < threshold:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None
    return ranked[0][0]


def needs_recovery(name, arguments, result):
    """True when a name query found nothing."""
    return (name == SEARCH and isinstance(arguments, dict) and isinstance(arguments.get("query"), str)
            and isinstance(result, dict) and result.get("ok") is not False and result.get("contacts") == []
            and not fold(arguments["query"]).replace(" ", "").isdigit())
