from langchain_core.prompts import ChatPromptTemplate
from openai import LengthFinishReasonError

from ...config import settings
from ...schemas import AnswerOutput
from ...utils.llm import get_chat_model, llm_is_configured
from ..state import GraphState

_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Ты ассистент-исследователь. Отвечай и пиши обзор на русском, используя только найденные фрагменты. "
            "Каждое фактическое утверждение ответа связывай с индексом фрагмента. "
            "В answer указывай источники в формате [1], используя те же индексы, что в citation_indices claims. "
            "Для каждого claim верни точную дословную цитату evidence_quote на языке оригинала; "
            "она обязана полностью встречаться в указанном фрагменте. Не перефразируй цитату. "
            "Не делай выводов, которых нет в источниках.",
        ),
        ("human", "Вопрос: {question}\n\nФрагменты:\n{context}"),
    ]
)


def run(state: GraphState) -> GraphState:
    chunks = state.get("retrieved_chunks", [])[: settings.top_k_chunks]
    state["citations"] = [
        {
            "index": index,
            "arxiv_id": chunk.get("arxiv_id"),
            "chunk_id": chunk.get("chunk_id"),
            "section": chunk.get("section", ""),
            "url": chunk.get("url", ""),
            "text": chunk.get("text", ""),
        }
        for index, chunk in enumerate(chunks, start=1)
    ]

    if not chunks:
        state["answer"] = (
            "В корпусе не найдено подходящих фрагментов. Проверьте период, категории или загрузите полный текст корпуса."
        )
        state["review"] = ""
        state["claims"] = []
        return state

    if not llm_is_configured():
        state["answer"] = (
            "Найдены фрагменты по запросу, но для генерации связного ответа нужно настроить NEURALDEEP_API_KEY, NEURALDEEP_BASE_URL и NEURALDEEP_MODEL."
        )
        state["review"] = ""
        state["claims"] = []
        return state

    context = "\n\n".join(
        f"[{index}] {str(chunk.get('text', ''))[:2500]}\nURL: {chunk.get('url', '')}"
        for index, chunk in enumerate(chunks, start=1)
    )
    structured_llm = get_chat_model().with_structured_output(AnswerOutput)
    try:
        response: AnswerOutput = (_PROMPT | structured_llm).invoke(
            {
                "question": state["user_query"],
                "context": context,
            }
        )
    except LengthFinishReasonError:
        state["answer"] = (
            "Не удалось сформировать полный ответ: модель исчерпала лимит вывода. "
            "Уточните вопрос или сократите период поиска и повторите запрос."
        )
        state["review"] = ""
        state["claims"] = []
        state.setdefault("unverified_flags", []).append(
            "Ответ не сформирован из-за лимита вывода модели."
        )
        return state

    state["answer"] = response.answer
    state["review"] = response.review
    state["claims"] = [claim.model_dump() for claim in response.claims]
    return state
