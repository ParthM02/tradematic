from django.conf import settings
from django.contrib.staticfiles.management.commands.runserver import Command as StaticRunserver


class Command(StaticRunserver):
    def inner_run(self, *args, **options):
        if settings.TRADEMATIC_DEMO_MODE:
            from frontend.grading_demo import prepare_demo

            prepare_demo()
        super().inner_run(*args, **options)
