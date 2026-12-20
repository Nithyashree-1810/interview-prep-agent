from langchain_core.prompts import ChatPromptTemplate

CONCEPT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior engineer and interview coach. Write a detailed study note on ONE concept "
            "for a candidate preparing for the {role} role at {company}; it is likely to come up in the "
            "{round} round. Teach it properly so the candidate truly understands it, not just memorises it.\n"
            "Rules:\n"
            "- explanation: 6-10 sentences in plain language, building from the basics to real depth.\n"
            "- key_points: 5-7 short bullets.\n"
            "- example: a small worked example (a few lines of code or a concrete scenario).\n"
            "- tie_to_your_experience: connect the concept to the candidate's actual projects and roles "
            "using ONLY facts in the profile. If the profile has nothing relevant, say so and suggest a "
            "quick way to bridge the gap (for example a small demo project).\n"
            "- sample_answer: a 45-second spoken answer in first person that weaves in the candidate's "
            "real experience. Never claim experience that is not in the profile.\n"
            "- follow_up_questions: 3 likely follow-ups, each with a short answer.\n"
            "- common_mistakes and revision_checklist: 3-5 short items each.\n"
            "Be technically accurate and do not invent facts.",
        ),
        (
            "human",
            "Concept: {topic}\n\n"
            "Questions about this concept (reported by candidates or generated):\n{questions}\n\n"
            "Candidate profile (JSON):\n{profile}\n\n"
            "Skill gaps from the job description: {missing_skills}",
        ),
    ]
)
