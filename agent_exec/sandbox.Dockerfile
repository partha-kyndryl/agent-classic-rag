# The agent's sandbox: python 3.13 (pinned by digest) plus PyYAML, for documents' YAML front matter.
# Bump the tag in config/experiment.yaml (agent_exec.sandbox.image) whenever this file changes.
FROM docker.io/library/python@sha256:2d44738ebf4ce5f63b9d9ea871e9c7cfdc0426f7b0c97cac915fd88ded1d86bb
RUN pip install --no-cache-dir pyyaml==6.0.2
