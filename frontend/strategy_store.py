from frontend.strategy_runtime import validate_artifact


def validate_version(version):
    artifact = validate_artifact(version.artifact)
    if (
        artifact.get("sha256") != version.artifact_sha256
        or artifact.get("schema_version") != version.schema_version
        or artifact.get("language_version") != version.language_version
    ):
        raise ValueError("Saved strategy metadata does not match its artifact.")
    return artifact
