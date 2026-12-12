"""BM25: matching any of a query's words, ranked by how rare each is and how short the document.

Postgres's own ranking (``ts_rank``) has no notion of a word's rarity across the index, so a word in
every document counts as much as one in two, and its usual query (``websearch_to_tsquery``) needs
every word. Here a document matches if it has any of the query's rare plain words, or all of them
where every one is common (see ``Words``; a quoted phrase is still needed whole, and a ``-`` word
still excludes), and is ranked by BM25 (Robertson and Zaragoza,
"The Probabilistic Relevance Framework: BM25 and Beyond", 2009):

    score(d, q) = sum over the query's words t in d of  idf(t) * (k1 + 1) / (1 + k1 * (1 - b + b * |d| / avgdl))
    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

where N is the number of documents, df(t) the number holding t, |d| the number of distinct words in
d and avgdl its mean. A word counts once in a document (its term frequency is 1): an index's text
often repeats what it is about (a name and each way it is written), and that is no reason to rank it
higher.

The statistics (N, each word's df, the total length) are kept in a table beside each index table
(``<index table>_terms``): a row a word, and one row, the empty word, for the index's totals. The
backend's writes keep it current in the same transaction. An index written before the table existed
has no totals row; the first search builds the statistics from the index, and until then the writes
leave the table alone.
"""

from __future__ import annotations

import math
import re
from typing import Any

from django.contrib.postgres.search import SearchQuery
from django.db import connection, transaction
from django.db.models import FloatField
from django.db.models.expressions import RawSQL

TOTALS = ""  # the statistics row for the index's totals: documents (df) and their summed length
COMMON = 0.005  # the share of documents above which a word is common: see Words
COMMON_AT_LEAST = 100  # and the documents: a word in fewer is never common
K1 = 1.2
B = 0.75


def _tables(index_model) -> tuple[str, str]:
    qn = connection.ops.quote_name
    return qn(index_model._meta.db_table), qn(index_model.terms_model._meta.db_table)


def built(index_model) -> bool:
    _, terms = _tables(index_model)
    with connection.cursor() as cur:
        cur.execute(f"SELECT EXISTS (SELECT 1 FROM {terms} WHERE term = %s)", [TOTALS])
        return cur.fetchone()[0]


def rebuild(index_model) -> None:
    """The statistics made again from the index as it stands."""
    index, terms = _tables(index_model)
    with transaction.atomic(), connection.cursor() as cur:
        cur.execute(f"LOCK TABLE {terms} IN EXCLUSIVE MODE")
        cur.execute(f"DELETE FROM {terms}")
        cur.execute(
            f"INSERT INTO {terms} (term, df, length) "
            f"SELECT u.lexeme, count(*), 0 FROM {index} d, unnest(d.search_vector) u GROUP BY u.lexeme"
        )
        cur.execute(
            f"INSERT INTO {terms} (term, df, length) "
            f"SELECT %s, count(search_vector), coalesce(sum(length(search_vector)), 0) FROM {index}",
            [TOTALS],
        )


def shift(index_model, where: str, params: list[Any], sign: int) -> None:
    """Add (``sign`` 1) or take away (-1) the words of the documents ``where`` selects. Nothing is
    done to statistics not yet built: the first search builds them whole."""
    if not built(index_model):
        return
    index, terms = _tables(index_model)
    with connection.cursor() as cur:
        # in the words' order, so two writers lock the rows they share in the same order
        cur.execute(
            f"INSERT INTO {terms} AS t (term, df, length) "
            f"SELECT u.lexeme, %s * count(*), 0 FROM {index} d, unnest(d.search_vector) u "
            f"WHERE {where} GROUP BY u.lexeme ORDER BY u.lexeme "
            f"ON CONFLICT (term) DO UPDATE SET df = t.df + excluded.df",
            [sign, *params],
        )
        cur.execute(
            f"UPDATE {terms} SET df = df + %s * s.n, length = length + %s * s.len "
            f"FROM (SELECT count(search_vector) AS n, coalesce(sum(length(search_vector)), 0) AS len "
            f"FROM {index} d WHERE {where}) s WHERE term = %s",
            [sign, sign, *params, TOTALS],
        )


def clear(index_model) -> None:
    _, terms = _tables(index_model)
    with connection.cursor() as cur:
        cur.execute(f"DELETE FROM {terms}")
        cur.execute(
            f"INSERT INTO {terms} (term, df, length) VALUES (%s, 0, 0)", [TOTALS]
        )


# --------------------------------------------------------------------------- the query


def common_share() -> float:
    """The share of an index's documents above which a word is common: the
    connection's ``COMMON_WORD_SHARE``, 0.5% unless set."""
    from haystack import connections  # noqa: PLC0415

    return float(connections["default"].options.get("COMMON_WORD_SHARE", COMMON))


def common_words(config: str) -> frozenset[str]:
    """The connection's ``COMMON_WORDS``, as the text configuration has them:
    words common whatever their share (single letters among company names)."""
    from haystack import connections  # noqa: PLC0415

    listed = tuple(connections["default"].options.get("COMMON_WORDS", ()))
    if not listed:
        return frozenset()
    key = (config, listed)
    if key not in _common_words:
        with connection.cursor() as cur:
            cur.execute(
                "SELECT coalesce(array_agg(DISTINCT u), '{}') FROM "
                "unnest(tsvector_to_array(to_tsvector(%s::regconfig, %s))) u",
                [config, " ".join(listed)],
            )
            _common_words[key] = frozenset(cur.fetchone()[0])
    return _common_words[key]


_common_words: dict[tuple[str, tuple[str, ...]], frozenset[str]] = {}


def _quoted(lexeme: str) -> str:
    return "'" + lexeme.replace("\\", "\\\\").replace("'", "''") + "'"


class Words(SearchQuery):
    """A text's plain words, as an index has to hold them to match: any of its
    rare words, or, where every word is common, all of them.

    A word is common in an index when more than ``common_share()`` of its
    documents hold it, and more than ``COMMON_AT_LEAST`` ("inc" among company
    names, "the" in prose): a word in a few documents is cheap to match, however
    small the index. The connection's ``COMMON_WORDS`` are common whatever
    their share: words that say little of what a document is about, such as
    single letters among company names. A document
    holding only common words of the query is no match for it, though the words
    still add to the rank of those that are: Lucene's common terms query. Which
    words are common depends on the index, so they are found when the query is
    compiled against it."""

    def __init__(self, value: str, *, config=None):
        self.text, self.search_config = value, config
        super().__init__(value, config=config, search_type="plain")

    def as_sql(self, compiler, connection, function=None, template=None):
        index_model = compiler.query.model
        words, dfs, n, _ = statistics(index_model, self.text, self.search_config)
        common = max(common_share() * n, COMMON_AT_LEAST)
        listed = common_words(self.search_config)
        rare = [w for w, df in zip(words, dfs) if df <= common and w not in listed]
        joined = " | ".join(map(_quoted, rare)) or " & ".join(map(_quoted, words))
        sql = "%s::tsquery"
        if self.invert:
            sql = f"!!({sql})"
        return sql, [joined]


_PART = re.compile(r'(-?)"([^"]*)"|(-?)(\S+)')


def parse(text: str) -> tuple[list[str], list[str], list[tuple[str, bool]]]:
    """A query's plain words, the phrases it quotes, and what it excludes (each with whether it is
    quoted). ``OR`` is a word like any other: matching is already any of them."""
    words, phrases, excluded = [], [], []
    for m in _PART.finditer(text or ""):
        if m.group(2) is not None:
            if m.group(2).strip():
                (
                    excluded.append((m.group(2), True))
                    if m.group(1)
                    else phrases.append(m.group(2))
                )
        elif m.group(3) and len(m.group(4)) > 0 and m.group(4) != "-":
            excluded.append((m.group(4), False))
        else:
            words.append(m.group(4))
    return words, phrases, excluded


def matching(text: str, config: str):
    """What a document must match for the query: any of its words, each phrase it quotes, and none
    of what it excludes. None where the query asks nothing."""
    words, phrases, excluded = parse(text)
    query: SearchQuery | None = Words(" ".join(words), config=config) if words else None
    for p in phrases:
        q = SearchQuery(p, search_type="phrase", config=config)
        query = q if query is None else query & q
    for x, quoted in excluded:
        q = ~SearchQuery(x, search_type="phrase" if quoted else "plain", config=config)
        query = q if query is None else query & q
    return query


def ranking_words(text: str) -> str:
    """The words a document's rank counts: the plain ones and the phrases'."""
    words, phrases, _ = parse(text)
    return " ".join([*words, *phrases])


def statistics(
    index_model, text: str, config: str
) -> tuple[list[str], list[int], int, int]:
    """The text's words as the index has them, each with the number of documents
    holding it; and the index's document count and summed length."""
    if not built(index_model):
        rebuild(index_model)
    _, terms = _tables(index_model)
    with connection.cursor() as cur:
        cur.execute(
            "SELECT coalesce(array_agg(DISTINCT u), '{}') FROM unnest(tsvector_to_array(to_tsvector(%s::regconfig, %s))) u",
            [config, text],
        )
        words = sorted(cur.fetchone()[0])
        cur.execute(
            f"SELECT term, df, length FROM {terms} WHERE term = ANY(%s)",
            [[TOTALS, *words]],
        )
        rows = {term: (df, length) for term, df, length in cur.fetchall()}
    n, total = rows.get(TOTALS, (0, 0))
    return words, [rows.get(w, (0, 0))[0] for w in words], n, total


def weights(
    index_model, text: str, config: str
) -> tuple[list[str], list[float], float]:
    """The query's words as the index has them, each with its idf; and the mean document length."""
    words, dfs, n, total = statistics(index_model, text, config)
    idf = [math.log(1 + (n - df + 0.5) / (df + 0.5)) for df in dfs]
    return words, idf, ((total / n) if n else 1.0) or 1.0


def score(index_model, text: str, config: str, k1: float = K1, b: float = B) -> RawSQL:
    """A document's BM25 score for the query's words."""
    words, idf, avgdl = weights(index_model, ranking_words(text), config)
    index, _ = _tables(index_model)
    sv = f"{index}.search_vector"
    return RawSQL(
        f"coalesce((SELECT sum(q.idf) FROM unnest({sv}) u "
        f"JOIN unnest(%s::text[], %s::float8[]) AS q(term, idf) ON q.term = u.lexeme), 0) "
        f"* %s / (1 + %s * (1 - %s + %s * length({sv}) / %s))",
        (words, idf, k1 + 1, k1, b, b, avgdl),
        output_field=FloatField(),
    )
