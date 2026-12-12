"""BM25: matching any of a query's words, ranked by how rare each is and how short the document.

Postgres's own ranking (``ts_rank``) has no notion of a word's rarity across the index, so a word in
every document counts as much as one in two, and its usual query (``websearch_to_tsquery``) needs
every word. Here a document matches if it has any of the query's plain words (a quoted phrase is
still needed whole, and a ``-`` word still excludes), and is ranked by BM25 (Robertson and Zaragoza,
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
from django.db.models import FloatField, Func
from django.db.models.expressions import RawSQL

TOTALS = ""  # the statistics row for the index's totals: documents (df) and their summed length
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


class AnyWord(SearchQuery):
    """A text's words, any of them: ``plainto_tsquery``'s words, or-ed."""

    def __init__(self, value, *, config=None):
        super().__init__(value, config=config, search_type="plain")

    def as_sql(self, compiler, connection, function=None, template=None):
        sql, params = Func.as_sql(self, compiler, connection, function, template)
        sql = f"replace(({sql})::text, ' & ', ' | ')::tsquery"
        if self.invert:
            sql = f"!!({sql})"
        return sql, params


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
    query: SearchQuery | None = (
        AnyWord(" ".join(words), config=config) if words else None
    )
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


def weights(
    index_model, text: str, config: str
) -> tuple[list[str], list[float], float]:
    """The query's words as the index has them, each with its idf; and the mean document length."""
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
    avgdl = (total / n) if n else 1.0
    idf = [
        math.log(
            1 + (n - rows.get(w, (0, 0))[0] + 0.5) / (rows.get(w, (0, 0))[0] + 0.5)
        )
        for w in words
    ]
    return words, idf, avgdl or 1.0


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
