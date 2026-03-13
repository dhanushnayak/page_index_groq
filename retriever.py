import json
import os
import textwrap

import pageindex.utils as utils
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pageindex import PageIndexClient

load_dotenv()


class PageIndex_Wrapper:
    def __init__(self, docs_path=None, query=""):
        self.query = query
        self.pi_client = PageIndexClient(api_key=os.getenv("PAGEINDEX_API_KEY"))
        self.llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)
        self.chain_json = self.llm | JsonOutputParser()
        if docs_path is not None:
            self.doc_id = self.pi_client.submit_document(docs_path)["docs_id"]

    def _print_section(self, title: str, content: str) -> None:
        border = "-" * 72
        print(f"\n{border}")
        print(title)
        print(border)
        print(content)

    def _format_text(self, text: str, width: int = 72) -> str:
        cleaned_lines = [
            line.strip() for line in str(text).splitlines() if line.strip()
        ]
        if not cleaned_lines:
            return "N/A"
        return "\n".join(textwrap.fill(line, width=width) for line in cleaned_lines)

    def _print_node_preview(self, node_id: str, node: dict) -> None:
        title = node.get("title", "Untitled")
        page = node.get("page_index", "Unknown")
        summary = node.get("summary") or node.get("text", "")
        summary_preview = self._format_text(str(summary)[:280])
        content = (
            f"Node ID: {node_id}\n"
            f"Title: {title}\n"
            f"Page: {page}\n"
            f"Preview:\n{summary_preview}"
        )
        self._print_section("Retrieved Node", content)

    def set_tree(self):
        if self.pi_client.is_retrieval_ready(doc_id=self.doc_id):
            self.tree = self.pi_client.get_tree(doc_id=self.doc_id, node_summary=True)[
                "result"
            ]

            self.node_map = utils.create_node_mapping(self.tree)
            self.tree_without_text = utils.remove_fields(
                self.tree.copy(), fields=["text"]
            )

    def retriver(self):
        """
        LLM as Retriver
        """
        search_prompt = f"""
        you are given a question and a tree structure of a document.
        each node contains a node is, node title, and a corresponding summary.
        your task to find all nodes that are likely to conatins the answer to the question

        question : {self.query}

        Document tree structure:
        {json.dumps(self.tree_without_text,indent=2)}

        Please reply in the following JSON Format:
        {{
        "thinking": "<Your thinking process on which nodes are relavant to the question>",
        "node_list": ["node_id_1","node_id2",....,"node_id_n"]
        }}

        Directly return the final JSON structure. Do not output anything else.

        """

        self.tree_search_result = self.chain_json.invoke(search_prompt)

        self.tree_search_result["node_text"] = [
            self.node_map[node_id] for node_id in self.tree_search_result["node_list"]
        ]

        self.tree_search_result["joined_text"] = " ".join(
            self.tree_search_result["node_text"]
        )

        self._print_section(
            "Retriever Reasoning",
            self._format_text(self.tree_search_result.get("thinking", "")),
        )
        self._print_section(
            "Selected Nodes",
            ", ".join(self.tree_search_result.get("node_list", []))
            or "No nodes selected.",
        )

        for n in self.tree_search_result["node_list"]:
            node = self.node_map[n]
            self._print_node_preview(n, node)

        return self.tree_search_result
