from langgraph.graph import END, StateGraph

from .nodes import answer, extract, query_parse, retrieve, translate_table, verify_citations
from .state import GraphState


def build_graph():
    workflow = StateGraph(GraphState)
    workflow.add_node("parse_query", query_parse.run)
    workflow.add_node("retrieve", retrieve.run)
    workflow.add_node("generate_answer", answer.run)
    workflow.add_node("extract_table", extract.run)
    workflow.add_node("translate_table", translate_table.run)
    workflow.add_node("verify_citations", verify_citations.run)
    workflow.set_entry_point("parse_query")
    workflow.add_edge("parse_query", "retrieve")
    workflow.add_edge("retrieve", "generate_answer")
    workflow.add_edge("generate_answer", "extract_table")
    workflow.add_edge("extract_table", "verify_citations")
    workflow.add_edge("verify_citations", "translate_table")
    workflow.add_edge("translate_table", END)
    return workflow.compile()
