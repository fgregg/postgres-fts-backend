"""BM25: any of a query's words matches, ranked by rarity and shortness; the statistics kept by every write."""

import math

from django.test import TestCase

from postgres_fts_backend import bm25
from postgres_fts_backend.models import get_index_model
from tests.core.models import MockModel, MockTag
from tests.search_indexes import MockSearchIndex
from tests.test_backend import backend_setup, backend_teardown

# each document's text is its foo and its author ("writer"), so each holds one word more than these
TEXTS = {
    "alpha beta gamma": 4,
    "alpha delta": 3,
    "alpha": 2,
    "zeta omega alpha beta gamma delta epsilon": 8,
}


def foo(result):
    return result.text.split("\n")[0].strip()


class Indexed(TestCase):
    def setUp(self):
        self.index = MockSearchIndex()
        backend_setup(self, [self.index])
        tag = MockTag.objects.create(name="t")
        self.docs = {
            text: MockModel.objects.create(author="writer", foo=text, tag=tag)
            for text in TEXTS
        }
        self.Model = get_index_model(MockModel)
        self.Model.objects.all().delete()
        bm25.clear(self.Model)
        self.backend.update(self.index, MockModel.objects.all())

    def tearDown(self):
        backend_teardown(self)

    def found(self, query):
        return [foo(r) for r in self.backend.search(query)["results"]]

    def statistics(self):
        return dict(self.Model.terms_model.objects.values_list("term", "df"))


class TestBM25(Indexed):
    def test_any_word_matches(self):
        assert set(self.found("delta nowhere")) == {
            "alpha delta",
            "zeta omega alpha beta gamma delta epsilon",
        }

    def test_a_word_in_no_document_matches_nothing(self):
        assert self.found("nowhere") == []

    def test_more_and_rarer_words_rank_higher(self):
        # delta is in two documents, alpha in all four: the short one with both comes first
        assert self.found("alpha delta")[0] == "alpha delta"

    def test_the_shorter_document_ranks_higher(self):
        assert self.found("gamma") == [
            "alpha beta gamma",
            "zeta omega alpha beta gamma delta epsilon",
        ]

    def test_a_word_in_every_document_ranks_them_by_length(self):
        assert self.found("alpha") == sorted(TEXTS, key=lambda t: TEXTS[t])

    def test_the_score_is_bm25s(self):
        (doc,) = [
            r
            for r in self.backend.search("gamma")["results"]
            if foo(r) == "alpha beta gamma"
        ]
        n, avgdl, df = 4, sum(TEXTS.values()) / 4, 2
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        expected = (
            idf * (bm25.K1 + 1) / (1 + bm25.K1 * (1 - bm25.B + bm25.B * 4 / avgdl))
        )
        assert doc.score == expected or abs(doc.score - expected) < 1e-9

    def test_a_minus_word_excludes(self):
        assert set(self.found("alpha -beta")) == {"alpha delta", "alpha"}

    def test_a_quoted_phrase_is_needed_whole(self):
        assert set(self.found('"beta gamma"')) == {
            "zeta omega alpha beta gamma delta epsilon",
            "alpha beta gamma",
        }
        # the phrase is needed, and then any of the words
        assert self.found('"beta gamma" delta') == [
            "zeta omega alpha beta gamma delta epsilon"
        ]
        assert self.found('"gamma beta"') == []

    def test_the_statistics_are_kept_by_updates_and_removals(self):
        doc = self.docs["alpha delta"]
        doc.foo = "omega omega"
        doc.save()
        self.backend.update(self.index, [doc])
        self.backend.update(self.index, [doc])  # written twice, counted once
        self.backend.remove(self.docs["alpha"])
        kept = self.statistics()
        bm25.rebuild(self.Model)
        assert kept == self.statistics()
        assert (kept["omega"], kept["alpha"], kept[bm25.TOTALS]) == (2, 2, 3)

    def test_clearing_clears_the_statistics(self):
        self.backend.clear([MockModel])
        assert self.statistics() == {bm25.TOTALS: 0}
        self.backend.update(self.index, MockModel.objects.all())
        assert self.statistics()[bm25.TOTALS] == 4

    def test_an_index_without_statistics_gets_them_on_its_first_search(self):
        self.Model.terms_model.objects.all().delete()
        self.backend.update(self.index, [self.docs["alpha"]])  # left alone until built
        assert self.statistics() == {}
        assert self.found("gamma")[0] == "alpha beta gamma"
        assert self.statistics()[bm25.TOTALS] == 4

    def test_boosted_words_raise_the_rank(self):
        results = self.backend.search("alpha", boost={"epsilon": 10})
        assert foo(results["results"][0]) == "zeta omega alpha beta gamma delta epsilon"

    def test_the_command_makes_the_statistics_again(self):
        from django.core.management import call_command  # noqa: PLC0415

        self.Model.terms_model.objects.filter(term="alpha").update(df=99)
        call_command("rebuild_bm25_statistics", verbosity=0)
        assert self.statistics()["alpha"] == 4


class TestCommonWords(Indexed):
    """Over 30% of these four documents: alpha, beta, gamma, delta and the author,
    writer. Rare: zeta, omega, epsilon."""

    def setUp(self):
        super().setUp()
        from unittest.mock import patch  # noqa: PLC0415

        from haystack import connections  # noqa: PLC0415

        for p in (
            patch.object(bm25, "COMMON_AT_LEAST", 0),
            patch.dict(connections["default"].options, {"COMMON_WORD_SHARE": 0.3}),
        ):
            p.start()
            self.addCleanup(p.stop)

    LONG = "zeta omega alpha beta gamma delta epsilon"

    def test_a_document_must_hold_a_rare_word(self):
        assert self.found("alpha zeta") == [self.LONG]

    def test_where_every_word_is_common_all_are_needed(self):
        assert set(self.found("alpha delta")) == {"alpha delta", self.LONG}

    def test_a_rare_word_no_document_holds_finds_nothing(self):
        assert self.found("alpha nowhere") == []

    def test_common_words_still_rank(self):
        (doc,) = self.backend.search("epsilon delta")["results"]
        n, avgdl = 4, sum(TEXTS.values()) / 4
        idf = sum(math.log(1 + (n - df + 0.5) / (df + 0.5)) for df in (1, 2))
        norm = 1 + bm25.K1 * (1 - bm25.B + bm25.B * 8 / avgdl)
        assert abs(doc.score - idf * (bm25.K1 + 1) / norm) < 1e-9

    def test_the_count_is_of_the_matches(self):
        assert self.backend.search("alpha delta")["hits"] == 2

    def test_a_word_in_few_documents_is_never_common(self):
        bm25.COMMON_AT_LEAST = 100  # undone by the patch's cleanup
        assert len(self.found("alpha zeta")) == 4


class TestListedCommonWords(Indexed):
    """COMMON_WORDS are common whatever their share: here zeta, in one document."""

    def setUp(self):
        super().setUp()
        from unittest.mock import patch  # noqa: PLC0415

        from haystack import connections  # noqa: PLC0415

        p = patch.dict(connections["default"].options, {"COMMON_WORDS": ["Zeta"]})
        p.start()
        self.addCleanup(p.stop)

    LONG = "zeta omega alpha beta gamma delta epsilon"

    def test_a_listed_word_makes_no_match(self):
        assert set(self.found("zeta gamma")) == {"alpha beta gamma", self.LONG}

    def test_a_listed_word_still_ranks(self):
        assert self.found("zeta gamma")[0] == self.LONG

    def test_a_query_of_listed_words_needs_them_all(self):
        assert self.found("zeta") == [self.LONG]

    def test_beside_a_rare_word_a_listed_word_only_ranks(self):
        assert self.found("zeta beta") == [self.LONG, "alpha beta gamma"]
