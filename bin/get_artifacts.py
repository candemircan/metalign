from fastcore.script import call_parse
from huggingface_hub import snapshot_download


@call_parse
def main(
    patterns: str = "", # Comma-separated globs to fetch, e.g. "data/evals/brain_rsa/**,figures/**". Empty fetches everything.
    repo_id: str = "candemircan/metalign", # Dataset repo on the Hub holding the artifacts
):
    """
    Downloads metalign artifacts from the Hub into the working tree.

    Files land at their original relative paths (`data/evals/...`, `figures/...`), so no code path changes.
    Downloads are cached and resumable, so a repeated run only fetches what is missing.
    """
    snapshot_download(repo_id, repo_type="dataset", local_dir=".", allow_patterns=patterns.split(",") if patterns else None)
