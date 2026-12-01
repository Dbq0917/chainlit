"""Token budgeting for prompt context assembly.

When a conversation grows long, dumping every historical message into the
model request blows past the context window and keeps inflating cost. This
module assembles prompt messages against an explicit token budget:

1. The system prompt and the current-turn question are always kept.
2. Historical turns are added newest-first; the oldest whole turn that does
   not fit is dropped.
3. If the prompt is still over budget, the question is truncated in the
   middle, keeping both its head and tail.

The structural floor is the system prompt plus the per-message template
overhead of the question itself. A budget below that floor cannot be
satisfied; the system prompt is then kept whole and the question is reduced
to an empty string.

Token counts are stored on each entry (and persisted in step metadata). When
an old session is resumed, entries missing a count are estimated once and
written back so the count is never recomputed.
"""

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from chainlit.logger import logger

TOKEN_COUNT_KEY = "token_count"
TOKEN_CONTENT_HASH_KEY = "token_content_hash"

TRUNCATION_MARKER = "\n...[truncated]...\n"

# Per-message structural overhead added by chat templates (role delimiters,
# etc.). Kept conservative on purpose: underestimating history size is what
# caused the original context-overflow failures.
MESSAGE_OVERHEAD_TOKENS = 4


def estimate_tokens(content: str) -> int:
    """Estimate the number of tokens ``content`` would consume.

    Uses ``tiktoken`` when available and falls back to a deterministic
    heuristic that handles whitespace-delimited text and CJK characters.
    """

    if not content:
        return 0

    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(content))
    except Exception:
        # Fallback: one token per whitespace-separated word, plus one token
        # per non-whitespace character that is not part of such a word. This
        # keeps CJK-heavy content (roughly one token per glyph) honest.
        tokens = 0
        for word in content.split():
            tokens += 1
            if any(ord(char) > 0x2E7F for char in word):
                tokens += sum(1 for char in word if ord(char) > 0x2E7F)
        return max(tokens, 1)


def _content_hash(content: str) -> int:
    return int(hashlib.sha256(content.encode("utf-8")).hexdigest(), 16)


def entry_tokens(entry: Dict[str, Any]) -> int:
    """Return the cached token size of an entry, estimating it if missing."""

    content = entry.get("content") or ""
    metadata = entry.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        entry["metadata"] = metadata

    cached = metadata.get(TOKEN_COUNT_KEY)
    cached_hash = metadata.get(TOKEN_CONTENT_HASH_KEY)
    current_hash = _content_hash(content)

    if isinstance(cached, int) and cached >= 0 and cached_hash == current_hash:
        return cached

    count = estimate_tokens(content) + MESSAGE_OVERHEAD_TOKENS
    metadata[TOKEN_COUNT_KEY] = count
    metadata[TOKEN_CONTENT_HASH_KEY] = current_hash
    return count


def _truncate_middle(content: str, max_tokens: int) -> str:
    """Truncate ``content`` in the middle so it fits ``max_tokens``."""

    if estimate_tokens(content) <= max_tokens:
        return content

    marker_overhead = estimate_tokens(TRUNCATION_MARKER)
    if max_tokens <= marker_overhead:
        # No room for the marker: keep the head alone, which still preserves
        # the beginning of the question.
        return _fit_prefix(content, max(max_tokens, 0))

    head_budget = max((max_tokens - marker_overhead) // 2, 0)
    tail_budget = max(max_tokens - marker_overhead - head_budget, 0)

    head = _fit_prefix(content, head_budget)
    tail = _fit_suffix(content, tail_budget)

    return f"{head}{TRUNCATION_MARKER}{tail}"


def _fit_prefix(content: str, max_tokens: int) -> str:
    """Longest prefix of ``content`` whose token count stays in budget."""

    if max_tokens <= 0 or not content:
        return ""
    low, high = 0, len(content)
    while low < high:
        mid = (low + high + 1) // 2
        candidate = content[:mid]
        if not candidate or estimate_tokens(candidate) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return content[:low]


def _fit_suffix(content: str, max_tokens: int) -> str:
    """Longest suffix of ``content`` whose token count stays in budget."""

    if max_tokens <= 0 or not content:
        return ""
    low, high = 0, len(content)
    while low < high:
        mid = (low + high) // 2
        candidate = content[mid:]
        if not candidate or estimate_tokens(candidate) <= max_tokens:
            high = mid
        else:
            low = mid + 1
    return content[low:]


def build_budgeted_context(
    system_prompt: str,
    history: Sequence[Dict[str, Any]],
    question: str,
    max_tokens: int,
) -> List[Dict[str, str]]:
    """Assemble model messages within ``max_tokens``.

    Args:
        system_prompt: Instructions that must always be included.
        history: Chronological message dicts with ``role``/``content`` keys.
            Each dict may carry a ``metadata`` dict holding a cached token
            count; counts are filled in when absent.
        question: The current user question, always kept (possibly truncated
            in the middle if the budget cannot otherwise be honored).
        max_tokens: Hard token budget for the assembled messages.

    Returns:
        The list of ``{"role", "content"}`` messages to send to the model.
    """

    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")

    system_entry: Dict[str, Any] = {
        "role": "system",
        "content": system_prompt,
        "metadata": {},
    }
    question_entry: Dict[str, Any] = {
        "role": "user",
        "content": question,
        "metadata": {},
    }

    system_cost = entry_tokens(system_entry)

    # Group the history into conversational turns, keeping chronological
    # order. A turn starts at every user message and absorbs the messages
    # that follow it (typically the assistant reply).
    turns: List[List[Dict[str, Any]]] = []
    for entry in history:
        if entry.get("role") == "user" or not turns:
            turns.append([])
        turns[-1].append(entry)

    # Add turns newest-first, dropping an entire turn as soon as it does not
    # fit in the remaining budget.
    kept_turns: List[List[Dict[str, Any]]] = []
    used = system_cost
    for turn in reversed(turns):
        turn_cost = sum(entry_tokens(entry) for entry in turn)
        if used + turn_cost > max_tokens:
            continue
        used += turn_cost
        kept_turns.append(turn)
    kept_turns.reverse()

    question_cost = entry_tokens(question_entry)
    if used + question_cost > max_tokens:
        # Last resort: truncate the question in the middle, keeping head and
        # tail. The system prompt and every retained history turn stay intact.
        raw_question_budget = max(max_tokens - used - MESSAGE_OVERHEAD_TOKENS, 0)
        truncated = _truncate_middle(question, raw_question_budget)
        question_entry["content"] = truncated
        question_entry["metadata"] = {}
        entry_tokens(question_entry)

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in kept_turns:
        for entry in turn:
            messages.append({"role": entry["role"], "content": entry["content"]})
    messages.append({"role": "user", "content": question_entry["content"]})
    return messages


def _step_content(step: Dict[str, Any]) -> str:
    output = step.get("output")
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    return str(output)


def backfill_token_counts(
    steps: Sequence[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], int]]:
    """Estimate missing token counts on resumed steps and return backfills.

    A step is backfilled when its metadata has no cached count or the cached
    count was computed for different content. Each returned tuple contains
    the mutated step (its metadata is updated in place) and the new count,
    ready to be persisted via the data layer's ``update_step``.
    """

    backfilled: List[Tuple[Dict[str, Any], int]] = []
    for step in steps:
        metadata = step.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            step["metadata"] = metadata

        content = _step_content(step)
        cached = metadata.get(TOKEN_COUNT_KEY)
        cached_hash = metadata.get(TOKEN_CONTENT_HASH_KEY)
        current_hash = _content_hash(content)

        if isinstance(cached, int) and cached >= 0 and cached_hash == current_hash:
            continue

        count = estimate_tokens(content) + MESSAGE_OVERHEAD_TOKENS
        metadata[TOKEN_COUNT_KEY] = count
        metadata[TOKEN_CONTENT_HASH_KEY] = current_hash
        backfilled.append((step, count))

    return backfilled


async def backfill_and_persist_token_counts(
    steps: Sequence[Dict[str, Any]], data_layer: Optional[Any] = None
) -> List[Tuple[Dict[str, Any], int]]:
    """Backfill missing counts on resumed steps and write them back.

    Persistence failures are logged rather than raised: a failed write-back
    must not break session resume, and the count is simply recomputed on the
    next resume.
    """

    if data_layer is None:
        from chainlit.data import get_data_layer

        data_layer = get_data_layer()

    backfilled = backfill_token_counts(steps)
    if not data_layer:
        return backfilled

    for step, _count in backfilled:
        try:
            await data_layer.update_step(dict(step))
        except Exception as exc:
            logger.error(
                "Failed to persist backfilled token count for step %s: %s",
                step.get("id"),
                exc,
            )

    return backfilled
