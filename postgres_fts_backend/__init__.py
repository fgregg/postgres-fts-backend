from __future__ import annotations

import logging
import re
from datetime import date, datetime
from typing import Any, NotRequired, TypedDict

from django.apps import apps as django_apps
from django.conf import settings
from django.contrib.postgres.fields import ArrayField
from django.contrib.postgres.search import (
    SearchHeadline,
    SearchVector,
    TrigramSimilarity,
)
from django.core.exceptions import FieldDoesNotExist, FieldError
from django.db import DatabaseError, transaction
from django.db import models as django_models
from django.db.models import BooleanField, Count, F, FloatField, Func, Q, Value
from django.db.models.functions import Greatest, Trunc
from django.utils.encoding import force_str
from haystack import connections
from haystack.backends import (
    BaseEngine,
    BaseSearchBackend,
    BaseSearchQuery,
    SearchNode,
    log_query,
)
from haystack.constants import DJANGO_CT, DJANGO_ID
from haystack.indexes import EdgeNgramField, NgramField, SearchIndex
from haystack.models import SearchResult
from haystack.utils import get_model_ct

from postgres_fts_backend import bm25
from postgres_fts_backend.models import (
    AlignedUnionQuerySet,
    IndexQuerySet,
    generate_index_models,
    get_index_model,
)


def _ilike(field: str, word: str) -> Func:
    """``field ILIKE '%word%'``, with the word's own ``%``, ``_`` and ``\\``
    taken literally. A condition a ``gin_trgm_ops`` index on the field serves.
    """
    literal = word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return Func(
        F(field),
        Value(f"%{literal}%"),
        template="%(expressions)s",
        arg_joiner=" ILIKE ",
        output_field=BooleanField(),
    )


def _as_text(value: Any) -> str:
    """A value as a MultiValueField holds it: dates and datetimes in ISO form."""
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return force_str(value)


class _AnyOf(django_models.Lookup):
    """Whether any element of an array stands in a comparison with a value:
    `EXISTS (SELECT 1 FROM unnest(col) v WHERE v >= %s)`."""

    comparison = ""

    def get_db_prep_lookup(self, value, connection):
        return ("%s", list(value) if self.comparison == "between" else [value])

    def as_sql(self, compiler, connection):
        lhs, lhs_params = self.process_lhs(compiler, connection)
        _, rhs_params = self.process_rhs(compiler, connection)
        if self.comparison == "between":
            test = "v BETWEEN %s AND %s"
        else:
            test = f"v {self.comparison} %s"
        return (
            f"EXISTS (SELECT 1 FROM unnest({lhs}) AS v WHERE {test})",
            [*lhs_params, *rhs_params],
        )


_ANY_LOOKUPS = {}
for _name, _comparison in (
    ("gt", ">"),
    ("gte", ">="),
    ("lt", "<"),
    ("lte", "<="),
    ("range", "between"),
):
    _lookup = type(
        f"AnyOf_{_name}",
        (_AnyOf,),
        {"lookup_name": f"any_{_name}", "comparison": _comparison},
    )
    ArrayField.register_lookup(_lookup)
    _ANY_LOOKUPS[_name] = f"any_{_name}"


class FacetResults(TypedDict, total=False):
    fields: dict[str, list[tuple[Any, int]]]
    dates: dict[str, list[tuple[Any, int]]]
    queries: dict[str, int]


class SearchResponse(TypedDict):
    results: list[SearchResult]
    hits: int
    spelling_suggestion: str | None
    facets: NotRequired[FacetResults]


class _CtInfo(TypedDict):
    model: type[django_models.Model]
    field_names: list[str]


default_app_config = "postgres_fts_backend.apps.PostgresFTSConfig"

log = logging.getLogger("haystack")


def _field_names(index: SearchIndex) -> list[str]:
    return [name for name in index.fields if name not in ("django_ct", "django_id")]


def _resolve_field_name(field_name: str) -> str:
    if field_name.endswith("_exact"):
        return field_name[:-6]
    return field_name


def _parse_range_value(
    value: str, model_field: django_models.Field
) -> str | date | datetime:
    """Parse a range boundary value, coercing ISO datetime strings for date fields."""
    if isinstance(model_field, django_models.DateField) and not isinstance(
        model_field, django_models.DateTimeField
    ):
        # Strip time/timezone suffix from ISO datetime strings (e.g. 2024-01-01T00:00:00Z)
        return date.fromisoformat(value[:10])
    if isinstance(model_field, django_models.DateTimeField):
        # Handle both 2024-01-01T00:00:00Z and 2024-01-01 formats
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is not None and not settings.USE_TZ:
            dt = dt.replace(tzinfo=None)
        return dt
    return value


class IndexSearch:
    def __init__(
        self,
        qs: IndexQuerySet,
        index: SearchIndex,
        search_config: str,
        has_rank: bool = False,
        search_text: str | None = None,
    ) -> None:
        self.qs = qs
        self.index = index
        self.search_config: str = search_config
        self.has_rank: bool = has_rank
        self.search_text: str | None = search_text
        self.score_field: str = "rank"
        self.highlight_field: str | None = None

    @classmethod
    def from_query_string(
        cls,
        index_model: type[django_models.Model],
        index: SearchIndex,
        search_config: str,
        query_string: str,
    ) -> IndexSearch:
        if query_string == "*":
            qs = index_model.objects.all().annotate(  # type: ignore[attr-defined]
                rank=Value(0, output_field=FloatField())
            )
            return cls(qs, index, search_config)

        if ":" in query_string and not query_string.startswith('"'):
            field, _, value = query_string.partition(":")
            if field:
                content_field = index.get_content_field()
                if field == content_field:
                    return cls(
                        index_model.objects.search(value, config=search_config),  # type: ignore[attr-defined]
                        index,
                        search_config,
                        has_rank=True,
                        search_text=value,
                    )
                try:
                    index_model._meta.get_field(field)
                except FieldDoesNotExist:
                    pass  # Fall through to full-text search
                else:
                    qs = index_model.objects.filter(**{field: value}).annotate(  # type: ignore[attr-defined]
                        rank=Value(0, output_field=FloatField())
                    )
                    return cls(qs, index, search_config)

        return cls(
            index_model.objects.search(query_string, config=search_config),  # type: ignore[attr-defined]
            index,
            search_config,
            has_rank=True,
            search_text=query_string,
        )

    @classmethod
    def from_orm_query(
        cls,
        index_model: type[django_models.Model],
        index: SearchIndex,
        search_config: str,
        orm_query: Q,
    ) -> IndexSearch:
        content_search_text = orm_query.content_search_text  # type: ignore[attr-defined]
        try:
            qs = index_model.objects.filter(orm_query)  # type: ignore[attr-defined]
        except FieldError:
            # The Q object references fields that don't exist on this model's
            # index table (e.g. cross-model search with model-specific fields).
            qs = index_model.objects.none()  # type: ignore[attr-defined]
        fuzzy_terms = getattr(orm_query, "fuzzy_terms", None) or []
        fuzzy_ranked = False
        if content_search_text:
            qs = qs.ranked(content_search_text, config=search_config)
        elif fuzzy_terms:
            # A fuzzy match with no text query has nothing else to rank it,
            # so rank by how similar the match is: the closest come first.
            similarities = [
                TrigramSimilarity(field, value) for field, value in fuzzy_terms
            ]
            try:
                qs = qs.annotate(
                    rank=(
                        Greatest(*similarities)
                        if len(similarities) > 1
                        else similarities[0]
                    )
                )
                fuzzy_ranked = True
            except FieldError:
                qs = qs.annotate(rank=Value(0, output_field=FloatField()))
        else:
            qs = qs.annotate(rank=Value(0, output_field=FloatField()))
        return cls(
            qs,
            index,
            search_config,
            has_rank=bool(content_search_text) or fuzzy_ranked,
            search_text=content_search_text,
        )

    def narrow(self, narrow_queries: list[str]) -> None:
        for nq in narrow_queries:
            # Range query: field:[start TO end]
            range_match = re.match(r"^(\w+):\[(.+?) TO (.+?)\]$", nq)
            if range_match:
                field = range_match.group(1)
                start, end = range_match.group(2), range_match.group(3)
                col = _resolve_field_name(field)
                try:
                    model_field = self.qs.model._meta.get_field(col)
                except FieldDoesNotExist:
                    # As below: an absent field excludes this model from a
                    # multi-model search rather than being a caller error.
                    self.qs = self.qs.none()
                    return
                filters = {}
                if start != "*":
                    filters[f"{col}__gte"] = _parse_range_value(start, model_field)
                if end != "*":
                    filters[f"{col}__lt"] = _parse_range_value(end, model_field)
                if filters:
                    self.qs = self.qs.filter(**filters)
                continue

            # Exact match, quoted or bare: field:"value" or field:value.
            # Solr and the Haystack docs both use the bare form, so accept it.
            match = re.match(r'^(\w+):"(.*)"$', nq) or re.match(r"^(\w+):(\S+)$", nq)
            if not match:
                raise ValueError(
                    f"Cannot parse narrow query {nq!r}. Expected "
                    'field:"value", field:value, or field:[start TO end].'
                )
            field, value = match.group(1), match.group(2)
            col = _resolve_field_name(field)
            try:
                model_field = self.qs.model._meta.get_field(col)
            except FieldDoesNotExist:
                # Not an error: narrow() runs against each model's index in a
                # multi-model search, and a field that exists on only some of
                # them should exclude the rest. Only an unparseable query is a
                # caller mistake.
                self.qs = self.qs.none()
                return
            if isinstance(model_field, ArrayField):
                self.qs = self.qs.filter(**{f"{col}__contains": [value]})
            else:
                self.qs = self.qs.filter(
                    **{col: _coerce_narrow_value(model_field, value)}
                )

    def highlight(self) -> None:
        if self.search_text is None:
            return
        content_field = self.index.get_content_field()
        sq = bm25.matching(self.search_text, self.search_config)
        if sq is None:
            return
        self.qs = self.qs.annotate(
            headline=SearchHeadline(content_field, sq, config=self.search_config)
        )
        self.highlight_field = content_field

    def boost(self, boost_dict: dict[str, float]) -> None:
        if not self.has_rank or not boost_dict:
            return
        annotations: dict[str, Any] = {}
        combined: Any = F("rank")
        for i, (term, weight) in enumerate(boost_dict.items()):
            alias = f"_boost_{i}"
            annotations[alias] = bm25.score(self.qs.model, term, self.search_config)
            combined = combined * (1.0 + F(alias) * weight)
        annotations["_boosted_rank"] = combined
        self.qs = self.qs.annotate(**annotations)
        self.score_field = "_boosted_rank"

    def count(self) -> int:
        return self.qs.count()

    def facets(
        self,
        facets: list[str] | None = None,
        date_facets: dict[str, Any] | None = None,
        query_facets: list[tuple[str, str]] | None = None,
    ) -> FacetResults:
        result: FacetResults = {}

        if facets:
            result["fields"] = {}
            for field_name in facets:
                col = _resolve_field_name(field_name)
                model_field = self.qs.model._meta.get_field(col)
                if isinstance(model_field, ArrayField):
                    facet_qs = (
                        self.qs.annotate(_facet_val=Func(F(col), function="unnest"))
                        .values("_facet_val")
                        .annotate(count=Count("id"))
                        .order_by("-count", "_facet_val")
                    )
                    result["fields"][field_name] = [
                        (row["_facet_val"], row["count"]) for row in facet_qs
                    ]
                else:
                    facet_qs = (
                        self.qs.values(col)
                        .annotate(count=Count("id"))
                        .order_by("-count", col)
                    )
                    result["fields"][field_name] = [
                        (row[col], row["count"]) for row in facet_qs
                    ]

        if date_facets:
            result["dates"] = {}
            for field_name, facet_opts in date_facets.items():
                col = _resolve_field_name(field_name)
                gap_by = facet_opts["gap_by"]
                start_date = facet_opts["start_date"]
                end_date = facet_opts["end_date"]
                facet_qs = (
                    self.qs.filter(
                        **{
                            f"{col}__gte": start_date,
                            f"{col}__lt": end_date,
                        }
                    )
                    .annotate(bucket=Trunc(col, gap_by))
                    .values("bucket")
                    .annotate(count=Count("id"))
                    .order_by("bucket")
                )
                result["dates"][field_name] = [
                    (row["bucket"], row["count"]) for row in facet_qs
                ]

        if query_facets:
            result["queries"] = {}
            for field_name, value in query_facets:
                col = _resolve_field_name(field_name)
                count = self.qs.filter(**{col: value}).count()
                result["queries"][f"{field_name}_{value}"] = count

        return result

    def results(
        self,
        sort_by: list[str] | None = None,
        start_offset: int = 0,
        end_offset: int | None = None,
        result_class: type = SearchResult,
    ) -> list[SearchResult]:
        qs = self.qs

        # Ordering — always include a tiebreaker for stable pagination. Without
        # one, rows that tie (every row, when nothing ranks them) come back in
        # whatever order the plan produces, and that differs between the
        # queries for two pages: pages overlap and rows are skipped.
        if sort_by:
            qs = qs.order_by(*sort_by, DJANGO_ID)
        elif self.has_rank:
            qs = qs.order_by(f"-{self.score_field}", DJANGO_ID)
        else:
            qs = qs.order_by(DJANGO_ID)

        # Pagination
        if end_offset is not None:
            qs = qs[start_offset:end_offset]
        elif start_offset:
            qs = qs[start_offset:]

        # Materialize
        model = self.index.get_model()
        field_names = _field_names(self.index)
        app_label = model._meta.app_label
        model_name = model._meta.model_name

        results = []
        for obj in qs:
            stored_fields = {fn: getattr(obj, fn) for fn in field_names}
            # 'score' is a reserved positional arg of SearchResult.__init__
            stored_fields.pop("score", None)
            # Haystack document id ("app.model.pk"). update_index --remove reads
            # it via values_list("pk", "id") and passes it back to remove(), so
            # without it stale-record purging silently no-ops on a None id.
            stored_fields["id"] = f"{app_label}.{model_name}.{obj.django_id}"
            if self.highlight_field:
                headline = getattr(obj, "headline", None)
                if headline:
                    stored_fields["highlighted"] = {self.highlight_field: [headline]}
            rank = getattr(obj, self.score_field, None)
            score = float(rank) if self.has_rank and rank is not None else 0
            results.append(
                result_class(
                    app_label, model_name, obj.django_id, score, **stored_fields
                )
            )
        return results


class MultiIndexSearch:
    """Wraps multiple IndexSearch instances for cross-model search."""

    def __init__(
        self, searches: list[tuple[IndexSearch, type[django_models.Model]]]
    ) -> None:
        self.searches = searches

    def count(self) -> int:
        return sum(s.count() for s, _model in self.searches)

    def facets(
        self,
        facets: list[str] | None = None,
        date_facets: dict[str, Any] | None = None,
        query_facets: list[tuple[str, str]] | None = None,
    ) -> FacetResults:
        merged: FacetResults = {}

        if facets:
            merged["fields"] = {}
            for field_name in facets:
                col = _resolve_field_name(field_name)
                combined_counts: dict[Any, int] = {}
                for s, model in self.searches:
                    index_model = get_index_model(model)
                    try:
                        index_model._meta.get_field(col)
                    except FieldDoesNotExist:
                        continue
                    sub = s.facets(facets=[field_name])
                    for value, count in sub.get("fields", {}).get(field_name, []):
                        combined_counts[value] = combined_counts.get(value, 0) + count
                merged["fields"][field_name] = sorted(
                    # ``x[0] is None`` keeps a null facet value sortable next to
                    # real (str / int / bool) values across models, instead of
                    # raising ``'<' not supported between str and NoneType``.
                    combined_counts.items(),
                    key=lambda x: (-x[1], x[0] is None, x[0]),
                )

        if date_facets:
            merged["dates"] = {}
            for field_name, facet_opts in date_facets.items():
                col = _resolve_field_name(field_name)
                combined_buckets: dict[Any, int] = {}
                for s, model in self.searches:
                    index_model = get_index_model(model)
                    try:
                        index_model._meta.get_field(col)
                    except FieldDoesNotExist:
                        continue
                    sub = s.facets(date_facets={field_name: facet_opts})
                    for bucket, count in sub.get("dates", {}).get(field_name, []):
                        combined_buckets[bucket] = (
                            combined_buckets.get(bucket, 0) + count
                        )
                merged["dates"][field_name] = sorted(combined_buckets.items())

        if query_facets:
            merged["queries"] = {}
            for field_name, value in query_facets:
                col = _resolve_field_name(field_name)
                total = 0
                for s, model in self.searches:
                    index_model = get_index_model(model)
                    try:
                        index_model._meta.get_field(col)
                    except FieldDoesNotExist:
                        continue
                    sub = s.facets(query_facets=[(field_name, value)])
                    key = f"{field_name}_{value}"
                    total += sub.get("queries", {}).get(key, 0)
                merged["queries"][f"{field_name}_{value}"] = total

        return merged

    def results(
        self,
        sort_by: list[str] | None = None,
        start_offset: int = 0,
        end_offset: int | None = None,
        result_class: type = SearchResult,
    ) -> list[SearchResult]:
        # These are uniform across all searches (same kwargs applied to each)
        first_search = self.searches[0][0]
        score_field = first_search.score_field
        has_rank = first_search.has_rank
        highlight_field = first_search.highlight_field

        # Build the aligned union
        union_qs: IndexQuerySet | AlignedUnionQuerySet = first_search.qs
        for s, model in self.searches[1:]:
            union_qs = union_qs.aligned_union(s.qs)

        # Per-model lookup: field_names and model identity vary across indexes
        ct_map: dict[str, _CtInfo] = {
            get_model_ct(model): {
                "model": model,
                "field_names": _field_names(s.index),
            }
            for s, model in self.searches
        }

        # Ordering — always include tiebreakers for stable pagination
        if sort_by:
            ordered_qs = union_qs.order_by(*sort_by, "django_ct", "django_id")
        else:
            ordered_qs = union_qs.order_by("-rank", "django_ct", "django_id")

        # Pagination
        if end_offset is not None:
            ordered_qs = ordered_qs[start_offset:end_offset]
        elif start_offset:
            ordered_qs = ordered_qs[start_offset:]

        # Materialize
        results = []
        for row in ordered_qs:
            info = ct_map[row["django_ct"]]
            model = info["model"]

            stored_fields = {fn: row.get(fn) for fn in info["field_names"]}
            # 'score' is a reserved positional arg of SearchResult.__init__
            stored_fields.pop("score", None)
            # Haystack document id ("app.model.pk"); see the single-model note.
            stored_fields["id"] = (
                f"{model._meta.app_label}.{model._meta.model_name}."
                f"{row['django_id']}"
            )

            if highlight_field and "headline" in row and row["headline"]:
                stored_fields["highlighted"] = {highlight_field: [row["headline"]]}

            rank = row.get(score_field)
            score = float(rank) if has_rank and rank is not None else 0

            results.append(
                result_class(
                    model._meta.app_label,
                    model._meta.model_name,
                    row["django_id"],
                    score,
                    **stored_fields,
                )
            )
        return results


class PostgresFTSSearchBackend(BaseSearchBackend):
    # websearch_to_tsquery operators. OR is stripped by clean() since
    # there is no escape mechanism. Negation (-) and phrase quotes ("...")
    # are handled natively and don't need escaping.
    RESERVED_WORDS = ("OR",)
    RESERVED_CHARACTERS = ()

    def __init__(self, connection_alias, **connection_options):
        super().__init__(connection_alias, **connection_options)
        self.search_config = connection_options.get("SEARCH_CONFIG", "english")

    def build_schema(self, fields):
        return generate_index_models()

    def update(self, index, iterable, commit=True):
        try:
            model = index.get_model()
            index_model = get_index_model(model)
            field_names = _field_names(index)
            content_field = index.get_content_field()

            rows = []
            for obj in iterable:
                prepared = index.full_prepare(obj)
                defaults = {fn: prepared.get(fn) for fn in field_names}
                rows.append(
                    index_model(
                        django_ct=prepared[DJANGO_CT],
                        django_id=prepared[DJANGO_ID],
                        # Haystack document boost; absent unless the index sets
                        # prepared_data['boost'] in prepare().
                        boost=prepared.get("boost", 1.0),
                        **defaults,
                    )
                )

            if rows:
                with transaction.atomic():
                    ct = get_model_ct(model)
                    ids = [r.django_id for r in rows]
                    written = "d.django_ct = %s AND d.django_id = ANY(%s)"
                    bm25.shift(index_model, written, [ct, ids], -1)
                    index_model.objects.bulk_create(
                        rows,
                        update_conflicts=True,
                        unique_fields=["django_ct", "django_id"],
                        update_fields=[*field_names, "boost"],
                    )
                    index_model.objects.filter(
                        django_ct=get_model_ct(model),
                        django_id__in=[r.django_id for r in rows],
                    ).update(
                        search_vector=SearchVector(
                            content_field, config=self.search_config
                        )
                    )
                    bm25.shift(index_model, written, [ct, ids], 1)
        except DatabaseError:
            if not self.silently_fail:
                raise
            log.exception("Failed to update index for %s", index)

    def remove(self, obj_or_string, commit=True):
        try:
            if isinstance(obj_or_string, str):
                # String format: "app_label.model_name.pk"
                parts = obj_or_string.split(".", 2)
                if len(parts) != 3:
                    raise ValueError(
                        "String identifier must be 'app_label.model_name.pk', "
                        f"got '{obj_or_string}'"
                    )
                model = django_apps.get_model(parts[0], parts[1])
                django_ct = get_model_ct(model)
                django_id = parts[2]
            else:
                model = type(obj_or_string)
                django_ct = get_model_ct(model)
                django_id = force_str(obj_or_string.pk)

            index_model = get_index_model(model)
            with transaction.atomic():
                bm25.shift(
                    index_model,
                    "d.django_ct = %s AND d.django_id = %s",
                    [django_ct, django_id],
                    -1,
                )
                index_model.objects.filter(
                    django_ct=django_ct, django_id=django_id
                ).delete()
        except DatabaseError:
            if not self.silently_fail:
                raise
            log.exception("Failed to remove document '%s'", obj_or_string)

    def clear(self, models=None, commit=True):
        try:
            if models is None:
                ui = connections["default"].get_unified_index()
                models = ui.get_indexes().keys()

            for model in models:
                index_model = get_index_model(model)
                with transaction.atomic():
                    index_model.objects.all().delete()
                    bm25.clear(index_model)
        except DatabaseError:
            if not self.silently_fail:
                raise
            log.exception("Failed to clear index")

    @log_query
    def search(self, query_string: str, **kwargs: Any) -> SearchResponse:
        if not query_string or not query_string.strip():
            return {"results": [], "hits": 0, "spelling_suggestion": None}

        try:
            ui = connections["default"].get_unified_index()

            requested_models = kwargs.get("models")
            if requested_models:
                model_index_pairs = [(m, ui.get_index(m)) for m in requested_models]
            else:
                model_index_pairs = list(ui.get_indexes().items())

            orm_query = kwargs.pop("orm_query", None)

            result_class = kwargs.get("result_class", SearchResult)
            sort_by = kwargs.get("sort_by")
            start_offset = int(kwargs.get("start_offset", 0))
            end_offset = (
                int(kwargs["end_offset"])
                if kwargs.get("end_offset") is not None
                else None
            )

            # Build IndexSearch per model
            searches = []
            for model, index in model_index_pairs:
                index_model = get_index_model(model)
                if orm_query is not None:
                    s = IndexSearch.from_orm_query(
                        index_model, index, self.search_config, orm_query
                    )
                else:
                    s = IndexSearch.from_query_string(
                        index_model, index, self.search_config, query_string
                    )

                if narrow_queries := kwargs.get("narrow_queries"):
                    s.narrow(narrow_queries)
                if boost := kwargs.get("boost"):
                    s.boost(boost)
                if kwargs.get("highlight"):
                    s.highlight()

                searches.append((s, model))

            if len(searches) == 1:
                # Single-model path (no behavior change)
                s, model = searches[0]
                total_count = s.count()
                facets = s.facets(
                    facets=kwargs.get("facets"),
                    date_facets=kwargs.get("date_facets"),
                    query_facets=kwargs.get("query_facets"),
                )
                results = s.results(sort_by, start_offset, end_offset, result_class)
            else:
                # Multi-model path
                multi = MultiIndexSearch(searches)
                total_count = multi.count()
                facets = multi.facets(
                    facets=kwargs.get("facets"),
                    date_facets=kwargs.get("date_facets"),
                    query_facets=kwargs.get("query_facets"),
                )
                results = multi.results(sort_by, start_offset, end_offset, result_class)

            response: SearchResponse = {
                "results": results,
                "hits": total_count,
                "spelling_suggestion": None,
            }
            if facets:
                response["facets"] = facets
            return response
        except DatabaseError:
            if not self.silently_fail:
                raise
            log.exception("Failed to search with query '%s'", query_string)
            return {"results": [], "hits": 0, "spelling_suggestion": None}

    def prep_value(self, value: Any) -> Any:
        return value

    def more_like_this(
        self,
        model_instance: django_models.Model,
        additional_query_string: str | None = None,
        result_class=None,
    ) -> None:
        raise NotImplementedError(
            "postgres_fts_backend does not support more_like_this. "
            "PostgreSQL has no native document similarity feature."
        )


class ORMSearchNode(SearchNode):
    def as_orm_query(self, query_fragment_callback):
        result = []
        for child in self.children:
            if hasattr(child, "as_orm_query"):
                result.append(child.as_orm_query(query_fragment_callback))
            else:
                expression, value = child
                field, filter_type = self.split_expression(expression)
                result.append(query_fragment_callback(field, filter_type, value))

        query = Q()
        if self.connector == self.AND:
            for subquery in result:
                query &= subquery
        elif self.connector == self.OR:
            for subquery in result:
                query |= subquery

        if query and self.negated:
            query = ~query

        return query


# Solr and Elasticsearch spell booleans "true"/"false" in query syntax, and so
# does most code written against Haystack. Django's BooleanField.to_python
# accepts "True" but rejects "true", so a narrow query written for another
# backend would raise ValidationError here. Normalise instead.
_TRUE = frozenset({"true", "t", "1", "yes"})
_FALSE = frozenset({"false", "f", "0", "no"})


def _coerce_narrow_value(model_field: django_models.Field, value: str) -> Any:
    """A narrow query's string value, in the type its column expects."""
    if isinstance(model_field, django_models.BooleanField):
        lowered = value.strip().lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(
            f"Cannot narrow boolean field {model_field.name!r} on {value!r}; "
            "expected true or false."
        )
    return value


class ORMSearchQuery(BaseSearchQuery):
    # ``BaseSearchQuery.__init__`` is unannotated, so mypy skips its body and
    # cannot infer a type for the offsets it sets. Redeclare it here.
    end_offset: int | None

    def __init__(self, using="default"):
        super().__init__(using=using)
        self.query_filter = ORMSearchNode()
        self.content_search_text = None
        self.fuzzy_terms: list[tuple[str, str]] = []

    def clean(self, query_fragment):
        if not isinstance(query_fragment, str):
            return query_fragment

        words = query_fragment.split()
        cleaned_words = [
            w for w in words if w.upper() not in self.backend.RESERVED_WORDS
        ]
        return " ".join(cleaned_words)

    def build_not_query(self, query_string):
        return f"-{query_string}"

    def _is_multivalued(self, field):
        """Check if a haystack field is multivalued (maps to ArrayField)."""
        ui = connections["default"].get_unified_index()
        for index in ui.get_indexes().values():
            if field in index.fields:
                return index.fields[field].is_multivalued
        return False

    def _ngram_kind(self, field):
        """Return ``"edge"`` if *field* is an EdgeNgramField, ``"full"`` if a
        plain NgramField, else ``None``. EdgeNgramField subclasses NgramField,
        so it must be checked first."""
        ui = connections["default"].get_unified_index()
        for index in ui.get_indexes().values():
            field_obj = index.fields.get(field)
            if field_obj is None:
                continue
            if isinstance(field_obj, EdgeNgramField):
                return "edge"
            if isinstance(field_obj, NgramField):
                return "full"
        return None

    def _ngram_query(self, field, value, edge):
        """Build an n-gram autocomplete match for *field*.

        For an EdgeNgramField (``edge=True``) every query word must *begin* a
        word in the field — a case-insensitive regex anchored at a word
        boundary (``\\m``). For a plain NgramField it must appear anywhere — a
        case-insensitive substring. Both lookups are accelerated by the field's
        ``gin_trgm_ops`` index (pg_trgm supports ``~*`` / ``ILIKE``), so no
        extra column or index is needed.

        The substring match is written as ``ILIKE`` and not as Django's
        ``icontains``. Django renders ``icontains`` as ``UPPER(col) LIKE
        UPPER(pattern)``, and an index on ``col`` cannot serve a condition on
        ``UPPER(col)``: every substring search read the whole table.
        """
        words = [w for w in re.split(r"\s+", str(value).strip()) if w]
        if not words:
            # An empty autocomplete term matches nothing rather than everything.
            return Q(pk__in=[])
        query = Q()
        for word in words:
            if edge:
                query &= Q(**{f"{field}__iregex": r"\m" + re.escape(word)})
            else:
                query &= Q(_ilike(field, word))
        return query

    def build_query_fragment(self, field, filter_type, value):
        if hasattr(value, "prepare"):
            value = value.prepare(self)

        if filter_type == "content":
            if field == "content":
                self.content_search_text = value
                match = bm25.matching(value, self.backend.search_config)
                if match is None:
                    return Q(pk__in=[])
                return Q(search_vector=match)
            if self._is_multivalued(field):
                return Q(**{f"{field}__contains": [value]})
            ngram_kind = self._ngram_kind(field)
            if ngram_kind is not None:
                return self._ngram_query(field, value, edge=ngram_kind == "edge")
            return Q(**{f"{field}__trigram_similar": value})

        if filter_type == "fuzzy":
            self.fuzzy_terms.append((field, str(value)))
            return Q(**{f"{field}__trigram_similar": value})

        if filter_type == "in":
            value = list(value)
            if not value:
                return Q(pk__in=[])
        elif filter_type == "range":
            value = (value[0], value[1])

        # For MultiValueField (ArrayField), use array containment.
        if filter_type == "exact" and self._is_multivalued(field):
            return Q(**{f"{field}__contains": [value]})

        # A range on a MultiValueField matches where any of its values is in
        # it, as Solr and Elasticsearch match one. The values are text, so
        # they compare as text: ISO dates order as dates, numbers do not.
        if filter_type in _ANY_LOOKUPS and self._is_multivalued(field):
            if filter_type == "range":
                value = [_as_text(value[0]), _as_text(value[1])]
            else:
                value = _as_text(value)
            return Q(**{f"{field}__{_ANY_LOOKUPS[filter_type]}": value})

        # contains/startswith/endswith → case-insensitive Django lookups
        lookup = {
            "contains": "icontains",
            "startswith": "istartswith",
            "endswith": "iendswith",
        }.get(filter_type, filter_type)

        return Q(**{f"{field}__{lookup}": value})

    def build_query(self):
        # Rebuilt from the filter each time, so terms do not pile up when the
        # query is built again for a count or another page.
        self.fuzzy_terms = []
        final_query = self.query_filter.as_orm_query(self.build_query_fragment)
        if not final_query:
            return Q()
        return final_query

    def matching_all_fragment(self):
        return Q()

    def run(self, spelling_query=None, **kwargs):
        final_query = self.build_query()
        search_kwargs = self.build_params(spelling_query=spelling_query)

        if kwargs:
            search_kwargs.update(kwargs)

        final_query.content_search_text = self.content_search_text
        final_query.fuzzy_terms = list(self.fuzzy_terms)
        search_kwargs["orm_query"] = final_query

        results = self.backend.search("*", **search_kwargs)
        self._results = results.get("results", [])
        self._hit_count = results.get("hits", 0)
        self._facet_counts = self.post_process_facets(results)
        self._spelling_suggestion = results.get("spelling_suggestion", None)

    def get_count(self) -> int:
        """Hit count without fetching the hits.

        ``BaseSearchQuery.get_count`` sets ``end_offset = 1`` first, precisely
        so that counting does not consume the whole result set. Overriding it
        without that window made ``.count()`` build a ``SearchResult`` for
        every match to return one integer -- 4.6s on a 28k-row index against
        24ms for the equivalent COUNT(*), and unbounded memory in the size of
        the result set rather than the page.
        """
        return super().get_count()

    def get_facet_counts(self) -> FacetResults:
        """Facet counts without fetching the hits.

        Facets are computed by their own GROUP BY queries against the filtered
        queryset and do not read the hydrated results, so the same one-row
        window the base class uses for counting applies here too. The base
        class runs unwindowed, which is reasonable for Solr -- facets ride back
        with the results there -- but pure waste for this backend.
        """
        if self._facet_counts is None:
            if not self.end_offset:
                self.end_offset = 1
            self.run()
        return self._facet_counts


class PostgresFTSEngine(BaseEngine):
    backend = PostgresFTSSearchBackend
    query = ORMSearchQuery
