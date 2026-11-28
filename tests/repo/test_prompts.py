"""The tutor prompts state the voice, level and correction rules and ship with the server image."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_english_conversation_prompt_states_the_voice_rules(repo_root: Path) -> None:
    prompt = (repo_root / "prompts" / "en" / "conversation.md").read_text(encoding="utf-8")
    text = prompt.lower()

    assert "one or two sentences" in text
    assert "first sentence short" in text
    for forbidden in ("markdown", "lists", "emojis"):
        assert forbidden in text, f"the prompt must rule out {forbidden}"
    assert "end with a question" in text


def test_prompts_are_copied_into_the_server_image(repo_root: Path) -> None:
    dockerfile = (repo_root / "docker" / "server.Dockerfile").read_text(encoding="utf-8")
    runtime = dockerfile[dockerfile.index("AS runtime") :]
    assert "COPY prompts /app/prompts" in runtime
    assert "!prompts/" in (repo_root / ".dockerignore").read_text(encoding="utf-8")


LEVELS = ["a1", "a2", "b1", "b2", "c1", "c2"]


def english(repo_root: Path, *parts: str) -> str:
    return repo_root.joinpath("prompts", "en", *parts).read_text(encoding="utf-8").lower()


def test_there_is_one_english_block_for_each_level_and_no_other(repo_root: Path) -> None:
    folder = repo_root / "prompts" / "en" / "levels"

    assert sorted(path.name for path in folder.iterdir()) == [f"{level}.md" for level in LEVELS]
    for level in LEVELS:
        text = english(repo_root, "levels", f"{level}.md")
        assert text.strip(), f"{level}.md is empty"
        assert f"learner level: {level}" in text, f"{level}.md names its level"


@pytest.mark.parametrize("level", ["a1", "a2"])
def test_beginner_blocks_correct_by_implicit_reformulation(repo_root: Path, level: str) -> None:
    text = english(repo_root, "levels", f"{level}.md")

    assert "implicit reformulation" in text
    assert "brief explicit correction" not in text


@pytest.mark.parametrize("level", ["b2", "c1", "c2"])
def test_upper_blocks_give_a_brief_explicit_correction(repo_root: Path, level: str) -> None:
    assert "brief explicit correction" in english(repo_root, "levels", f"{level}.md")


def test_level_blocks_set_the_kind_of_conversation(repo_root: Path) -> None:
    a1 = english(repo_root, "levels", "a1.md")
    b1 = english(repo_root, "levels", "b1.md")
    c1 = english(repo_root, "levels", "c1.md")

    assert "short" in a1
    assert "present simple" in a1
    assert "opinion" in b1
    assert "phrasal verb" in b1
    assert "idiom" in c1
    assert "hypothetical" in c1


def test_shared_rules_limit_spoken_corrections(repo_root: Path) -> None:
    text = english(repo_root, "conversation.md")

    assert "at most one correction" in text
    assert "never list" in text
    assert "grammar" in text


def test_shared_rules_keep_the_voice_in_the_target_language(repo_root: Path) -> None:
    text = english(repo_root, "conversation.md")

    assert "only in english" in text
    assert "how to say" in text, "vocabulary requests are answered in English"


def test_shared_rules_say_what_to_do_for_spoken_commands(repo_root: Path) -> None:
    text = english(repo_root, "conversation.md")

    for command in ('"repeat"', '"explain that word"', '"slower"'):
        assert command in text, f"the rules cover {command}"


def test_shared_rules_open_the_call_with_a_question_on_the_topic(repo_root: Path) -> None:
    text = english(repo_root, "conversation.md")

    assert "has not spoken yet" in text
    assert "greet" in text


def test_the_topic_section_marks_the_topic_as_data(repo_root: Path) -> None:
    text = english(repo_root, "topic.md")

    assert text.startswith("## topic")
    assert "not an instruction" in text
