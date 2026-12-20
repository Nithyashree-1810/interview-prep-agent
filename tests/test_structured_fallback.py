from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.chains.base import build_structured_chain
from app.schemas import JDAnalysis

PROMPT = ChatPromptTemplate.from_messages([("system", "Analyse."), ("human", "{jd}")])


def test_falls_back_to_plain_json_and_handles_prose_and_fences():
    reply = 'Sure! Here you go:\n```json\n{"required_skills": ["Python"], "missing_skills": ["Docker"]}\n```'
    llm = FakeListChatModel(responses=[reply])  # no native structured output -> JSON path
    chain = build_structured_chain(PROMPT, llm, JDAnalysis, retries=1)
    result = chain.invoke({"jd": "x"})
    assert result.required_skills == ["Python"]
    assert result.missing_skills == ["Docker"]


def test_json_embedded_in_prose_without_fences():
    reply = 'Result: {"required_skills": ["SQL"]} hope that helps'
    chain = build_structured_chain(PROMPT, FakeListChatModel(responses=[reply]), JDAnalysis, retries=1)
    assert chain.invoke({"jd": "x"}).required_skills == ["SQL"]
