"""Reliable structured output across free models.

1. Primary: the provider's native structured output (tool calling / JSON schema).
2. Fallback: ask for plain JSON in the prompt and parse it ourselves.
Small/free models sometimes answer in prose instead of calling the tool; the fallback catches that.
"""
import json
import re
from typing import Optional, Type

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from app.utils.logger import get_logger

log = get_logger(__name__)


def _message_text(msg) -> str:
    content = getattr(msg, "content", msg)
    if isinstance(content, list):  # some providers return a list of content parts
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _json_candidates(text: str):
    """Yield possible JSON strings found in an LLM reply."""
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    yield from fenced
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        yield text[start : end + 1]
    yield text


def _make_parser(schema: Type[BaseModel]):
    def parse(msg) -> BaseModel:
        text = _message_text(msg)
        last_error: Optional[Exception] = None
        for candidate in _json_candidates(text):
            try:
                return schema.model_validate(json.loads(candidate.strip()))
            except Exception as exc:  # JSON error or schema mismatch: try the next candidate
                last_error = exc
        raise OutputParserException(f"Could not parse model output as {schema.__name__}: {last_error}")

    return RunnableLambda(parse)


def build_structured_chain(
    prompt: ChatPromptTemplate,
    llm,
    schema: Type[BaseModel],
    retries: int = 2,
    name: Optional[str] = None,
):
    format_instructions = PydanticOutputParser(pydantic_object=schema).get_format_instructions()
    json_prompt = ChatPromptTemplate.from_messages(
        [*prompt.messages, ("human", "{format_instructions}\n\nReply with ONLY the JSON object, no other text.")]
    ).partial(format_instructions=format_instructions)
    json_chain = json_prompt | llm | _make_parser(schema)

    try:
        primary = prompt | llm.with_structured_output(schema)
        chain = primary.with_fallbacks([json_chain])
    except NotImplementedError:  # model has no native structured output
        chain = json_chain

    chain = chain.with_retry(stop_after_attempt=retries) if retries > 1 else chain
    # Readable run name + tags so each chain is easy to find and filter in LangSmith
    run_name = name or f"{schema.__name__}_chain"
    return chain.with_config({"run_name": run_name, "tags": ["chain", run_name]})
