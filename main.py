import argparse
import textwrap

from langchain_classic.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from retriever import PageIndex_Wrapper

parser = argparse.ArgumentParser(
    description="Query a document with PageIndex and print a clean answer."
)

parser.add_argument(
    "-p", "--path", type=str, required=True, help="Path to the PDF file"
)
parser.add_argument("-q", "--query", type=str, required=True, help="Question to ask")

args = parser.parse_args()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)


def print_section(title: str, content: str) -> None:
    border = "=" * 72
    print(f"\n{border}")
    print(title)
    print(border)
    print(content)


def format_response(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "No response was generated."
    return "\n".join(textwrap.fill(line, width=72) for line in lines)


def build_chainllm():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant, You answe the question with clear, concise answer based on given context provided.",
            ),
            ("human", "Context: {context}"),
            ("human", "Question: {question}"),
        ]
    )

    chain_qa = prompt | llm | StrOutputParser()
    return chain_qa


chain_qa = build_chainllm()
retriver_pageindex = PageIndex_Wrapper(docs_path=args.path, query=args.query)
retriver_result = retriver_pageindex.retriver()

res_retriver = retriver_result["joined_text"]

response = chain_qa.invoke({"question": args.query, "context": res_retriver})

print_section(
    "Document QA Run",
    f"File: {args.path}\nQuestion: {args.query}",
)
print_section("Answer", format_response(response))
