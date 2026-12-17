"""Docker sandbox for one question: the agent's bash commands run here, never on the host.

Enforced outside the model: read-only /corpus and /guides, no network, no host environment or
credentials, non-root user, read-only root filesystem, no capabilities, memory/CPU/PID limits,
a wall-clock timeout and an output cap. /work is writable scratch space, deleted with the question.
"""
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExecResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    elapsed_s: float
    timed_out: bool
    truncated: bool


def _truncate(text, limit):
    if len(text) <= limit:
        return text, False
    head = int(limit * 0.75)
    notice = f"\n... [TRUNCATED {len(text) - limit} chars; total {len(text)} chars] ...\n"
    return text[:head] + notice + text[-(limit - head):], True


class DockerSandbox:
    def __init__(self, corpus, guides_dir=None, *, image="python:3.13-slim", timeout_s=30,
                 memory="512m", cpus="1", pids_limit=64, tmp_size="64m", max_output_chars=16000):
        """corpus: a folder mounted at /corpus, or {domain: folder} mounted at /corpus/<domain>."""
        self.corpus = ({name: Path(p).resolve() for name, p in corpus.items()}
                       if isinstance(corpus, dict) else Path(corpus).resolve())
        self.guides_dir = Path(guides_dir).resolve() if guides_dir is not None else None
        folders = list(self.corpus.values()) if isinstance(self.corpus, dict) else [self.corpus]
        for d in (*folders, self.guides_dir):
            if d is not None and not d.is_dir():
                raise FileNotFoundError(f"not a directory: {d}")
        self.image, self.timeout_s, self.memory, self.cpus = image, timeout_s, memory, str(cpus)
        self.pids_limit, self.tmp_size, self.max_output_chars = pids_limit, tmp_size, max_output_chars
        self._work_dir = None

    def __enter__(self):
        self._work_dir = Path(tempfile.mkdtemp(prefix="holyfield_work_"))
        os.chmod(self._work_dir, 0o777)  # writable by the container's user 65534
        return self

    def __exit__(self, *exc):
        if self._work_dir is not None:
            shutil.rmtree(self._work_dir, ignore_errors=True)
        self._work_dir = None

    def run(self, command: str) -> ExecResult:
        if self._work_dir is None:
            raise RuntimeError("use DockerSandbox as a context manager")
        name = f"hf-exec-{uuid.uuid4().hex[:12]}"
        if isinstance(self.corpus, dict):
            mounts = [a for domain, p in sorted(self.corpus.items())
                      for a in ("-v", f"{p}:/corpus/{domain}:ro")]
        else:
            mounts = ["-v", f"{self.corpus}:/corpus:ro"]
        if self.guides_dir is not None:
            mounts += ["-v", f"{self.guides_dir}:/guides:ro"]
        cmd = ["docker", "run", "--rm", "-i", "--name", name, "--network=none", "--read-only",
               "--user", "65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
               "--pids-limit", str(self.pids_limit), "--memory", self.memory,
               "--memory-swap", self.memory, "--cpus", self.cpus,
               "--tmpfs", f"/tmp:rw,noexec,nosuid,size={self.tmp_size}", *mounts,
               "-v", f"{self._work_dir}:/work:rw", "-w", "/work", "-e", "HOME=/work",
               "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
               "-e", "LC_ALL=C.UTF-8", self.image, "bash", "-s"]
        env = {k: os.environ[k] for k in ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT",
                                          "DOCKER_CONFIG") if k in os.environ}
        env.setdefault("PATH", "/usr/bin:/bin:/opt/homebrew/bin")
        start = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(cmd, input=command, capture_output=True, text=True,
                                  timeout=self.timeout_s, env=env)
            exit_code, out, err = proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out, exit_code = True, 124
            out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            err = (err + f"\n[TIMEOUT after {self.timeout_s}s]").strip()
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10, env=env)
        stdout, cut_out = _truncate(out, self.max_output_chars)
        stderr, cut_err = _truncate(err, self.max_output_chars // 2)
        return ExecResult(command, exit_code, stdout, stderr, time.monotonic() - start, timed_out,
                          cut_out or cut_err)
