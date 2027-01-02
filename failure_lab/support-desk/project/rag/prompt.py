TEMPLATE = """Answer the customer from the manual extracts only.

{context}

Question: {question}
Answer:"""


def build_prompt(question, hits, max_chars):
    # Models attend best to text near the question, so the strongest extract goes last.
    ordered = list(reversed(hits))
    context = "\n\n".join(c["text"] for c in ordered)
    return TEMPLATE.format(context=context[:max_chars], question=question)
