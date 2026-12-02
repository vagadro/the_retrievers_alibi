"""
src/generator.py: the GENERATOR component.

Given a query and context (retrieved chunks), produce an answer grounded in
the context. The prompt is faithfulness-first: answer using the context, and
abstain when the context doesn't contain the answer.

    from src.generator import generate
    answer = generate("what is drift?", ["chunk text 1", "chunk text 2"])
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# v2 (2026-08-26): v1 said "do not use outside knowledge, even if you know
# the answer," full stop. That made the generator abstain even when it could
# trivially reason about entities the context DID retrieve (e.g. comparing
# two named places' general locations). That is a research-diagnosis problem, since
# it entangles generator over-caution with genuine context insufficiency. v2
# draws the line at introducing facts about things NOT in the context, not at
# reasoning about things that are.
prompt = ChatPromptTemplate.from_template(
    """
Answer the question using the context below as your source of facts. You may
reason about and compare entities that appear in the context (e.g. dates,
quantities, relative locations) using general knowledge, but do not introduce
facts, entities, or claims that are not supported by the context. If, even
with reasonable inference across the context, there is not enough information
to answer, say exactly: "I don't have enough information in the context to
answer that."

<CONTEXT>

{context}

</CONTEXT>

<QUESTION>

{question}

</QUESTION>

Answer:
"""
)




chain = prompt | llm | StrOutputParser()


def generate(query: str, context: list[str]) -> str:
    """Generate a grounded answer from the query and context chunks."""
    context_text = "\n\n".join(context)
    return chain.invoke({"question": query, "context": context_text})


# quick manual test: python -m src.generator
if __name__ == "__main__":

    ctx = [
        "Kiss and Tell is a 1945 American comedy film starring then 17-year-old "
        "Shirley Temple as Corliss Archer.",
        "Shirley Temple Black was an American actress and diplomat who later "
        "served as Chief of Protocol of the United States.",
    ]
    print(generate("What government position was held by the woman who "
                    "portrayed Corliss Archer in the film Kiss and Tell?", ctx))