# postgres-fts-backend

A [Django Haystack](https://django-haystack.readthedocs.io/) backend that uses
PostgreSQL's built-in full-text search. No external search service required.

## Requirements

- Python >= 3.12
- Django >= 5.0
- django-haystack >= 2.8.0
- PostgreSQL

## Installation

```bash
pip install postgres-fts-backend
```

Add to `INSTALLED_APPS`:

```python
INSTALLED_APPS = [
    "django.contrib.postgres",
    "haystack",
    "postgres_fts_backend",
    # ...
]
```

Set a migration module so the generated search index migrations live in
your project rather than inside the installed package:

```python
MIGRATION_MODULES = {
    "postgres_fts_backend": "myapp.search_migrations",
}
```

Configure Haystack:

```python
HAYSTACK_CONNECTIONS = {
    "default": {
        "ENGINE": "postgres_fts_backend.PostgresFTSEngine",
    },
}
```

To use a search configuration other than `"english"`:

```python
HAYSTACK_CONNECTIONS = {
    "default": {
        "ENGINE": "postgres_fts_backend.PostgresFTSEngine",
        "SEARCH_CONFIG": "spanish",
    },
}
```

## Other Peculiarities of this backend

### Build indexes through models and migrations

```bash
python manage.py build_postgres_schema
python manage.py migrate postgres_fts_backend
```

Run these two commands again whenever you change a `SearchIndex` definition.

### Ranking: BM25, any of the rare words

A text search matches documents holding *any* of the query's rare words and ranks
them by [BM25](https://en.wikipedia.org/wiki/Okapi_BM25): a word counts for more
the fewer documents hold it, and a match counts for more in a shorter document.
PostgreSQL's own `ts_rank` has no notion of how rare a word is, and its usual
query needs every word, so neither is used.

```python
SearchQuerySet().filter(content="acme widgets")       # acme or widgets, best first
SearchQuerySet().filter(content='"acme widgets" ltd')  # the phrase, then any other word
SearchQuerySet().filter(content="acme -widgets")       # acme, without widgets
```

A quoted phrase must be found whole, and a word after `-` excludes.

A word is *common* when more than 0.5% of an index's documents hold it, and more
than 100 ("inc" among company names, "the" in prose). A document holding only
common words of the query is no match for it, though those words still add to
the rank of the documents that are; where every word of the query is common,
all are needed. This is Lucene's common terms query, and keeps a query with a
common word from matching most of the index. The share is a connection option:

```python
HAYSTACK_CONNECTIONS = {
    "default": {
        "ENGINE": "postgres_fts_backend.PostgresFTSEngine",
        "COMMON_WORD_SHARE": 0.01,
    },
}
```

Words that say little of what a document is about can be named common whatever
their share, `COMMON_WORDS` (single letters among company names, say, where
"U S A" and "AT and T" would otherwise match on a letter). They are read through
the text configuration, as the documents are:

```python
HAYSTACK_CONNECTIONS = {
    "default": {
        "ENGINE": "postgres_fts_backend.PostgresFTSEngine",
        "COMMON_WORDS": list("abcdefghijklmnopqrstuvwxyz"),
    },
}
```
 A word
counts once in a document (BM25 with binary term frequency, k1 = 1.2,
b = 0.75), and a document's length is its number of distinct words.

The word statistics BM25 needs (how many documents hold each word, how many
documents there are, their mean length) are kept in a table beside each index
table, `<index table>_terms`, by the backend's own writes (`update`, `remove`,
`clear`). An index built before this table existed gets its statistics on its
first search. If you write to an index table yourself, past the backend, make
them again:

```bash
python manage.py rebuild_bm25_statistics
```

Every document matching the query is scored, so a query costs in proportion to
its matches: a few milliseconds for a company name among 100,000.

### Fuzzy search

Fuzzy queries use PostgreSQL's trigram similarity matching (`pg_trgm`):

```python
results = SearchQuerySet().filter(author__fuzzy="Janee")
```

The similarity threshold is controlled by PostgreSQL's
`pg_trgm.similarity_threshold` setting (default 0.3). To adjust it:

```sql
ALTER DATABASE mydb SET pg_trgm.similarity_threshold = 0.5;
```

### `more_like_this` not implemented
PostgreSQL FTS doesn't provide any facilities for this. It could be done, but I just need to think more about it.

### `spelling_suggestions` are not supported
