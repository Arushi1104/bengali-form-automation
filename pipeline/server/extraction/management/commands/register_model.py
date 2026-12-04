from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError

from extraction import services


class Command(BaseCommand):
    help = "Register a formnet checkpoint folder as a model version."

    def add_arguments(self, parser):
        parser.add_argument("checkpoint")
        parser.add_argument("--name")
        parser.add_argument("--activate", action="store_true")

    def handle(self, *args, **opts):
        try:
            mv = services.register_checkpoint(opts["checkpoint"], opts["name"], opts["activate"])
        except ValidationError as e:
            raise CommandError(e.messages[0])
        self.stdout.write(f"registered model {mv.pk}: {mv.name} ({mv.backend}, {mv.num_pages} pages)"
                          f"{' [active]' if mv.is_active else ''}")
