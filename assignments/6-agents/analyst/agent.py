"""Your agent. This is the file you build out.

What is here already works: a LangChain agent with a model from the factory, a short prompt and the
conversation history of one session. It has no tools, no memory and no compaction, so it cannot query
the database yet. Run `uv run chat.py` to talk to it and `uv run eval.py` to see its Capability Ledger.

Anything goes from here: tools, middleware, stores, your own classes and modules. Keep the contract from
`contract.py`: `build_analyst(workdir)` returns an object with `respond(...)` that returns a `Reply`.
"""

from __future__ import annotations

from pathlib import Path

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from analyst.contract import Reply
from analyst.model import get_model

SYSTEM_PROMPT = """You are a data analyst for the DataPulse product team. Answer business questions \
about the product database briefly: a number or a short table. Reply in the user's language."""


class Analyst:
    def __init__(self, workdir: Path) -> None:
        self.workdir = Path(workdir)
        self.agent = create_agent(
            get_model("agent"),
            tools=[],
            system_prompt=SYSTEM_PROMPT,
            checkpointer=InMemorySaver(),
        )

    def respond(self, user_id: str, team_id: str, session_id: str, message: str) -> Reply:
        state = self.agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            {"configurable": {"thread_id": f"{user_id}:{session_id}"}},
        )
        return Reply(answer=state["messages"][-1].text, sql=None, proposals=[])


def build_analyst(workdir: Path) -> Analyst:
    return Analyst(workdir)
