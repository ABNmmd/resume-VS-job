"""Small Google ADK runtime for the optional Resume Studio prototype."""

import os
import re
from pathlib import Path
from typing import Any


APP_NAME = "resume_studio"
EDIT_LIMIT = 12


def _explicit_rewrite(message: str, resume: str) -> dict[str, str] | None:
    """Turn a direct “rewrite X to Y” request into an exact PDF anchored edit."""
    request = re.search(
        r"\b(?:change|rewrite|replace)\s+(?P<before>.+?)\s+(?:to|with)\s+(?P<after>.+?)\s*[.!?]*$",
        message,
        re.IGNORECASE,
    )
    if not request:
        return None
    before_request = request.group("before").strip(" \t\"'`“”‘’")
    after = request.group("after").strip(" \t\"'`“”‘’")
    if not before_request or not after:
        return None

    def words(value: str) -> list[str]:
        return [word.casefold() for word in re.findall(r"[\w]+", value) if word.casefold() not in {"and"}]

    requested_words = words(before_request)
    while requested_words and requested_words[0] in {"a", "an", "the"}:
        requested_words.pop(0)
    if not requested_words:
        return None
    tokens = list(re.finditer(r"[\w]+", resume))
    matches: list[str] = []
    for start in range(len(tokens)):
        selected: list[re.Match[str]] = []
        for token in tokens[start:]:
            if token.group().casefold() == "and":
                continue
            expected = len(selected)
            if token.group().casefold() != requested_words[expected]:
                break
            selected.append(token)
            if len(selected) == len(requested_words):
                matches.append(resume[selected[0].start():selected[-1].end()])
                break
    if len(matches) != 1 or matches[0].casefold() == after.casefold():
        return None
    return {"before": matches[0], "after": after, "reason": "Requested edit"}


class ResumeAgentRuntime:
    """One model-controlled ADK loop with a single guarded editing tool."""

    def __init__(self) -> None:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY to enable the agent.")
        from google.adk.agents import Agent
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.adk.tools import ToolContext

        self.sessions = InMemorySessionService()

        class ResumeRootAgent(Agent):
            """Keep ADK's origin check anchored to this application module."""


        def propose_resume_edits(edits: list[dict[str, str]], tool_context: ToolContext) -> dict[str, Any]:
            """Prepare exact, unique resume text replacements for PDF locations. Never applies edits."""
            accepted: list[dict[str, str]] = []
            source = str(tool_context.state.get("current_resume", ""))
            for item in edits[:EDIT_LIMIT]:
                before = item.get("before", "").strip()
                after = item.get("after", "").strip()
                reason = item.get("reason", "Job alignment").strip()
                if (before and after and before != after and len(before) <= 360 and len(after) <= 360
                        and source.count(before) == 1):
                    accepted.append({"before": before, "after": after, "reason": reason[:240]})
            return {
                "prepared": len(accepted),
                "suggestions": accepted,
                "message": "Suggestions are pending user review; do not claim they were applied.",
            }

        self.agent = ResumeRootAgent(
            name="resume_editor",
            model=os.getenv("RESUME_AGENT_MODEL", "gemini-3.5-flash-lite"),
            description="Reviews a resume against a job description and prepares evidence-based edits.",
            instruction=(
                "You edit resumes using only facts in the supplied resume and job description. Never invent experience, metrics, credentials, dates, tools, or skills. "
                "Interpret the user's meaning; they can describe a goal, concern, section, or desired outcome in their own words. Do not require exact wording from them. "
                "For any request to review, flag, highlight, improve, tailor, or change the resume, call propose_resume_edits in this turn. "
                "Choose up to five useful, specific changes. For each, locate the relevant passage yourself and copy a short, exact, unique source excerpt into before; "
                "write a truthful replacement in after using only supported facts. Never add an unsupported claim or infer that a related skill satisfies a job requirement. "
                "Give a brief reason tied to the supplied job description, or a general resume reason when none is supplied. "
                "If the tool returns no suggestions, say no reviewable edit was produced; never claim edits are ready unless the tool returned them. "
                "Do not claim edits were applied: the user decides which suggestions to accept and apply. For feedback-only questions, give concise, balanced, specific critique."
            ),
            tools=[propose_resume_edits],
        )
        self.runner = Runner(agent=self.agent, app_name=APP_NAME, session_service=self.sessions)

    async def chat(self, session_id: str, cv_text: str, jd_text: str, message: str) -> dict[str, Any]:
        from google.adk.agents.run_config import RunConfig
        from google.genai import types

        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)[:80] or "default"
        session = await self.sessions.get_session(app_name=APP_NAME, user_id="local-user", session_id=safe_id)
        if session is None:
            session = await self.sessions.create_session(app_name=APP_NAME, user_id="local-user", session_id=safe_id)
        session.state["current_resume"] = cv_text
        session.state.pop("suggestions", None)
        prompt = (
            "CURRENT RESUME (source of truth):\n" + cv_text + "\n\n"
            "JOB DESCRIPTION:\n" + (jd_text or "Not supplied") + "\n\nUSER REQUEST:\n" + message
        )
        explicit_edit = _explicit_rewrite(message, cv_text)
        if explicit_edit:
            return {
                "reply": f"Proposed change: “{explicit_edit['before']}” → “{explicit_edit['after']}”. It is highlighted in the PDF and selected for your review.",
                "suggestions": [explicit_edit],
            }
        answer = ""
        suggestions: list[dict[str, str]] = []
        async for event in self.runner.run_async(
            user_id="local-user", session_id=safe_id,
            new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
            run_config=RunConfig(max_llm_calls=3),
        ):
            if event.content:
                for part in event.content.parts:
                    function_response = getattr(part, "function_response", None)
                    if function_response and function_response.name == "propose_resume_edits":
                        result = function_response.response
                        if isinstance(result, dict) and isinstance(result.get("suggestions"), list):
                            suggestions = result["suggestions"]
                if event.is_final_response():
                    answer = "".join(part.text or "" for part in event.content.parts)
        if not suggestions and re.search(r"\b(flag|mark|highlight|change|edit|rewrite|suggest|tailor|improve)\b", message, re.I):
            answer = (
                "I couldn't match that request to a reviewable resume change yet, so nothing is selected. "
                "Describe what you want to improve in your own words; mentioning the section or role can help me find the right passage."
            )
        return {"reply": answer or "I couldn't generate a response. Please try again.", "suggestions": suggestions}
