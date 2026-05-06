"""Agent skeletons."""

from multi_agent_research_lab.agents.analyst import run_analyst
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import run_researcher
from multi_agent_research_lab.agents.writer import run_writer
from multi_agent_research_lab.agents.supervisor import run_supervisor

__all__ = ["AnalystAgent", "CriticAgent", "ResearcherAgent", "SupervisorAgent", "WriterAgent"]
