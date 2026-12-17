"""Data Mesh partitioning: each domain is a folder its owner publishes, mounted at /corpus/<domain>.
A role sees only the domains its policy names: the other folders are never mounted, so access is
enforced by Docker, not by the prompt."""
from pathlib import Path


def authorized_mounts(role: str, policy: dict[str, list[str]], domains: dict[str, Path]) -> dict[str, Path]:
    """The domain folders `role` may read. Fail-closed: an unknown role or domain gets nothing."""
    return {d: domains[d] for d in policy.get(role, []) if d in domains and domains[d].is_dir()}
