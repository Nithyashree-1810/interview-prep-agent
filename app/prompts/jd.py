from langchain_core.prompts import ChatPromptTemplate

JD_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You compare a candidate profile with a job description. "
            "List the skills the JD requires, which of them the candidate clearly has "
            "(matched), and which are not evidenced in the profile (missing). "
            "Also list the key responsibilities of the role. Be concise.",
        ),
        ("human", "Candidate profile (JSON):\n{profile}\n\nJob description:\n{jd}"),
    ]
)
