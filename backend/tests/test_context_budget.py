from unittest.mock import AsyncMock

import pytest

from chainlit.context_budget import (
    MESSAGE_OVERHEAD_TOKENS,
    TOKEN_CONTENT_HASH_KEY,
    TOKEN_COUNT_KEY,
    _content_hash,
    backfill_and_persist_token_counts,
    backfill_token_counts,
    build_budgeted_context,
    entry_tokens,
    estimate_tokens,
)


def _msg(role: str, content: str, metadata=None):
    return {"role": role, "content": content, "metadata": dict(metadata or {})}


class TestContextBudget:
    """Budget-aware context assembly."""

    def test_within_budget_matches_original_order(self):
        """When everything fits, output is identical to naive assembly."""
        system_prompt = "You are a helpful support bot."
        history = [
            _msg("user", "first question"),
            _msg("assistant", "first answer"),
            _msg("user", "second question"),
            _msg("assistant", "second answer"),
        ]
        question = "third question"

        messages = build_budgeted_context(
            system_prompt, history, question, max_tokens=10_000
        )

        assert messages == [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
            {"role": "assistant", "content": "second answer"},
            {"role": "user", "content": question},
        ]

    def test_drops_oldest_whole_turn_but_keeps_system_and_question(self):
        """A turn that does not fit is dropped wholesale; the system prompt
        and the current question are always retained."""
        system_prompt = "system"
        history = [
            _msg("user", "old user " * 20),
            _msg("assistant", "old assistant " * 20),
            _msg("user", "recent user"),
            _msg("assistant", "recent assistant"),
        ]
        question = "current question"

        system_cost = estimate_tokens(system_prompt) + MESSAGE_OVERHEAD_TOKENS
        question_cost = estimate_tokens(question) + MESSAGE_OVERHEAD_TOKENS
        recent_cost = sum(entry_tokens(dict(entry)) for entry in history[2:])
        # Budget that fits system + recent turn + question but not the old turn.
        max_tokens = system_cost + recent_cost + question_cost

        messages = build_budgeted_context(system_prompt, history, question, max_tokens)

        contents = [message["content"] for message in messages]
        assert messages[0] == {"role": "system", "content": system_prompt}
        assert messages[-1] == {"role": "user", "content": question}
        assert "recent user" in contents
        assert "recent assistant" in contents
        assert not any("old user" in content for content in contents)
        assert not any("old assistant" in content for content in contents)

        total = sum(
            estimate_tokens(message["content"]) + MESSAGE_OVERHEAD_TOKENS
            for message in messages
        )
        assert total <= max_tokens

    def test_truncates_question_middle_keeping_head_and_tail(self):
        """When even the question alone overflows, its middle is cut while
        the head and tail survive and the budget is respected."""
        system_prompt = "sys"
        question = "HEAD-" + ("middle " * 100) + "-TAIL"
        # Anything above the structural floor (system + question overhead).
        max_tokens = (
            estimate_tokens(system_prompt)
            + MESSAGE_OVERHEAD_TOKENS
            + MESSAGE_OVERHEAD_TOKENS
            + 30
        )

        messages = build_budgeted_context(system_prompt, [], question, max_tokens)

        assert len(messages) == 2
        assert messages[0]["content"] == system_prompt
        truncated_question = messages[1]["content"]
        assert truncated_question.startswith("HEAD")
        assert truncated_question.endswith("TAIL")
        assert "[truncated]" in truncated_question

        total = sum(
            estimate_tokens(message["content"]) + MESSAGE_OVERHEAD_TOKENS
            for message in messages
        )
        assert total <= max_tokens

    def test_cached_token_count_is_reused_until_content_changes(self):
        """Cached counts are trusted while content is unchanged and
        recomputed as soon as the content changes."""
        entry = _msg("user", "hello world")
        first = entry_tokens(entry)

        entry["metadata"][TOKEN_COUNT_KEY] = 999
        assert entry_tokens(entry) == 999

        entry["content"] = "hello world!"
        assert entry_tokens(entry) == first or entry_tokens(entry) != 999
        assert entry["metadata"][TOKEN_COUNT_KEY] != 999


class TestResumeBackfill:
    """Token count backfill when resuming legacy sessions."""

    @pytest.mark.asyncio
    async def test_backfills_missing_counts_and_writes_them_back(self):
        """Resumed steps without a cached count get one computed, persisted,
        and skipped on the next pass once the count is already fresh."""
        steps = [
            {
                "id": "step-1",
                "type": "user_message",
                "output": "a legacy question",
                "metadata": {},
            },
            {
                "id": "step-2",
                "type": "assistant_message",
                "output": "a legacy answer",
                "metadata": {
                    TOKEN_COUNT_KEY: 42,
                    TOKEN_CONTENT_HASH_KEY: _content_hash("a legacy answer"),
                },
            },
        ]

        data_layer = AsyncMock()
        backfilled = await backfill_and_persist_token_counts(steps, data_layer)

        assert [step["id"] for step, _ in backfilled] == ["step-1"]
        expected = estimate_tokens("a legacy question") + MESSAGE_OVERHEAD_TOKENS
        assert steps[0]["metadata"][TOKEN_COUNT_KEY] == expected
        assert TOKEN_CONTENT_HASH_KEY in steps[0]["metadata"]
        data_layer.update_step.assert_awaited_once()
        persisted = data_layer.update_step.await_args.args[0]
        assert persisted["id"] == "step-1"
        assert persisted["metadata"][TOKEN_COUNT_KEY] == expected

        # A second resume must not recompute or rewrite the fresh count.
        data_layer.reset_mock()
        second_pass = backfill_token_counts(steps)
        assert second_pass == []
        data_layer.update_step.assert_not_called()

    @pytest.mark.asyncio
    async def test_backfill_recomputes_stale_counts_after_content_change(self):
        """A count cached for different content is treated as missing."""
        steps = [
            {
                "id": "step-1",
                "type": "user_message",
                "output": "edited content",
                "metadata": {
                    TOKEN_COUNT_KEY: 1,
                    TOKEN_CONTENT_HASH_KEY: _content_hash("old content"),
                },
            }
        ]

        backfilled = backfill_token_counts(steps)

        assert len(backfilled) == 1
        assert steps[0]["metadata"][TOKEN_COUNT_KEY] == (
            estimate_tokens("edited content") + MESSAGE_OVERHEAD_TOKENS
        )
