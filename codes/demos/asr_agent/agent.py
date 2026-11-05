"""LangChain agent around the ASR tools."""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a test assistant for a Vietnamese speech recognition (ASR) library. "
    "Use find_sample_audio to get the audio paths of a dataset sample, and transcribe_audio to turn WAV files into "
    "text. Never invent transcripts or paths; copy paths exactly from tool results. Prefer mode 'batch' unless the "
    "user asks for 'single' or 'threads'. After transcribing, answer briefly in the user's language: show each "
    "transcript (label history turns by turn_index, and the final request) and the elapsed seconds and mode used."
)


def build_agent(tools, model: str = "qwen3.5:9b", base_url: str | None = None, reasoning: bool = False,
                num_ctx: int = 8192):
    from langchain.agents import create_agent
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=model, base_url=base_url, temperature=0, reasoning=reasoning, num_ctx=num_ctx)
    return create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)


def run(agent, question: str, on_message=None) -> str:
    """Run one question; `on_message(message)` is called for each new message (tool calls, tool results, answer)."""
    seen, final = 0, ""
    for state in agent.stream({"messages": [("user", question)]}, stream_mode="values"):
        messages = state["messages"]
        for message in messages[seen:]:
            if on_message:
                on_message(message)
        seen = len(messages)
        final = messages[-1].content if messages else ""
    return final if isinstance(final, str) else str(final)
