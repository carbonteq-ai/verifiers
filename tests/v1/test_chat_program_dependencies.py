"""The bundled chat program must resolve an openai that accepts httpx timeouts."""

import re

from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM, CHAT_PROGRAM_SOURCE


def _dependencies(program: str) -> list[str]:
    match = re.search(r"^# dependencies = \[(.*)\]$", program, re.MULTILINE)
    assert match is not None
    return re.findall(r'"([^"]+)"', match.group(1))


def test_chat_program_keeps_openai_below_3():
    # openai 3 moved to httpx2 and rejects the httpx.Timeout that `core` passes,
    # so an unbounded "openai" broke every Null/Bash harness run when 3.x shipped.
    openai = [dep for dep in _dependencies(CHAT_PROGRAM) if dep.startswith("openai")]
    assert openai == ["openai>=2.54,<3"]


def test_bundled_source_carries_the_same_metadata():
    assert CHAT_PROGRAM_SOURCE.startswith(CHAT_PROGRAM)
