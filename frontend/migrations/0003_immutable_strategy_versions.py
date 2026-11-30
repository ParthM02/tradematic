from typing import ClassVar

from django.db import migrations


def protect_versions(apps, schema_editor):
    if schema_editor.connection.vendor != "postgresql":
        return
    schema_editor.execute("""
        CREATE FUNCTION tradematic_reject_version_changes() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'Saved strategy versions are immutable';
        END;
        $$
    """)
    schema_editor.execute("""
        CREATE TRIGGER tradematic_immutable_strategy_version
        BEFORE UPDATE OR DELETE ON tradematic_strategy_versions
        FOR EACH ROW EXECUTE FUNCTION tradematic_reject_version_changes()
    """)


def unprotect_versions(apps, schema_editor):
    if schema_editor.connection.vendor != "postgresql":
        return
    schema_editor.execute(
        "DROP TRIGGER IF EXISTS tradematic_immutable_strategy_version ON tradematic_strategy_versions"
    )
    schema_editor.execute("DROP FUNCTION IF EXISTS tradematic_reject_version_changes()")


class Migration(migrations.Migration):
    dependencies: ClassVar = [("frontend", "0002_assignment_runnerstatus")]
    operations: ClassVar = [migrations.RunPython(protect_versions, unprotect_versions)]
