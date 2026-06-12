from typing import Optional
from typing_extensions import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, BaseMessage
from langsmith import traceable

from app.config import get_settings

class AgentState(TypedDict):
    """
    State for the production agent.
    Uses Annotated with add_messages reducer for message accumulation.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    error: Optional[str]
    retry_count: int
    model_used: str

class ProductionAgent:
    """
    Production LangGraph agent with:
        - Retry on failure (model fallback)
        - Graceful error handling
        - LangSmith tracing
    """

    def __init__(self):
        settings = get_settings()

        self.primary_llm = ChatOllama(
            model=settings.primary_model,
            temperature=0, 
            timeout=30, 
            max_retries=0
        )

        self.fallback_llm = ChatOllama(
            model=settings.fallback_model,
            temperature=0, 
            timeout=30, 
            max_retries=0
        )

        self.max_retries = settings.max_retries
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph state machine."""

        def process_message(state: AgentState) -> dict:
            """Try to process the message with the primary model."""
            try:
                response = self.primary_llm.invoke(state["messages"])
                return{
                    "messages": [response],
                    "error": None,
                    "model_used": "primary",
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "retry_count": state["retry_count"] + 1,
                    "model_used": ""
                }
            
        def try_fallback(state: AgentState) -> dict:
            """Fallback to secondary model."""
            try:
                response = self.fallback_llm.invoke(state["messages"])
                return{
                    "messages": [response],
                    "error": None,
                    "model_used": "fallback",
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "retry_count": state["retry_count"] + 1,
                    "model_used": ""
                }
            
        def handle_error(state: AgentState) -> dict:
            """Return a graceful error message"""
            return {
                "messages": [
                    AIMessage(content=(
                        "I'm sorry, I'm having trouble processing your request right now."
                        "Please try again in a moment."
                    ))
                ],
                "model_used": "error_handler",
            }
        
        def route_after_process(state: AgentState) -> str:
            """Decide what to do after primary model attempt"""
            if state.get("error") is None:
                return "done"
            elif state["retry_count"] < self.max_retries:
                return "fallback"
            else:
                return "error"
            
        def route_after_fallback(state: AgentState) -> str:
            """Decide what to do after fallback attempt."""
            if state.get("error") is None:
                return "done"
            else:
                return "error"
            
        # Build the graph
        graph = StateGraph(AgentState)

        graph.add_node("process", process_message)
        graph.add_node("fallback", try_fallback)
        graph.add_node("error", handle_error)

        graph.add_edge(START, "process")
        graph.add_conditional_edges(
            "process",
            route_after_process,
            {"done": END, "fallback": "fallback", "error": "error"}
        )

        graph.add_conditional_edges(
            "fallback",
            route_after_fallback,
            {"done": END, "error": "error"}
        )

        graph.add_edge("error", END)

        return graph.compile(checkpointer=self.checkpointer)
    
    @traceable(name="production_agent_invoke")
    def invoke(self, message: str, thread_id: str = "default") -> dict:
        """
        Invoke the agent with a user message.
        Returns: {"response": str, "model_used": str, "error": str | None}
        """

        result = self.graph.invoke(
            {
                "messages": [HumanMessage(content=message)],
                "error": None,
                "retry_count": 0,
                "model_used": ""
            },
            config={"configurable": {"thread_id": thread_id}},
        )

        return {
            "response": result["messages"][-1].content,
            "model_used": result.get("model_used", "unknown"),
            "error": result.get("error")
        }

    async def astream(self, message: str, thread_id: str = "default"):
        """
        Token-level streaming variant of invoke().

        Yields {"type": "token", "text": str} for each LLM token, then one
        final {"type": "final", "response": str, "model_used": str,
        "error": str | None} read from the finished graph state.

        Note: the error-handler node returns a whole AIMessage (no LLM call),
        so its text arrives only in the final event — callers must render the
        final response even when no tokens were streamed.
        """
        config = {"configurable": {"thread_id": thread_id}}

        async for chunk, _meta in self.graph.astream(
            {
                "messages": [HumanMessage(content=message)],
                "error": None,
                "retry_count": 0,
                "model_used": "",
            },
            config=config,
            stream_mode="messages",
        ):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                yield {"type": "token", "text": chunk.content}

        state = self.graph.get_state(config).values
        yield {
            "type": "final",
            "response": state["messages"][-1].content,
            "model_used": state.get("model_used", "unknown"),
            "error": state.get("error"),
        }
