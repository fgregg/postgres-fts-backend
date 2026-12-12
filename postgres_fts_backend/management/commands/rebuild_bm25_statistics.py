from django.core.management.base import BaseCommand

from postgres_fts_backend import bm25
from postgres_fts_backend.models import generate_index_models


class Command(BaseCommand):
    help = (
        "Make the BM25 word statistics of every search index again from its "
        "table: needed only after writing to an index table past the backend."
    )

    def handle(self, *args, **options):
        for source_model, index_model in generate_index_models().items():
            bm25.rebuild(index_model)
            self.stdout.write(f"{source_model._meta.label}: rebuilt")
