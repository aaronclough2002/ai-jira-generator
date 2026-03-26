import json
import os
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# ----------------------------
# CONFIG
# ----------------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
JIRA_URL = os.getenv("JIRA_URL", "").rstrip("/")
JIRA_EMAIL = os.getenv("JIRA_EMAIL")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN")

PROJECT_KEY = "ATL"
PROJECT_LINK = f"{JIRA_URL}/jira/software/projects/{PROJECT_KEY}/summary" if JIRA_URL else ""

MODEL_NAME = "gpt-4o-mini"

if not OPENAI_API_KEY:
    raise ValueError("Missing OPENAI_API_KEY")
if not JIRA_URL or not JIRA_EMAIL or not JIRA_API_TOKEN:
    raise ValueError("Missing one or more Jira environment variables")

client = OpenAI(api_key=OPENAI_API_KEY)

st.set_page_config(page_title="AI Jira Planning Assistant", layout="wide")


# ----------------------------
# STYLING
# ----------------------------
def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #eef5ef 0%, #e7f0e9 100%);
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        .page-card {
            background: rgba(255, 255, 255, 0.92);
            border-radius: 22px;
            padding: 30px;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.06);
            border: 1px solid rgba(60, 90, 69, 0.12);
        }

        .hero-title {
            margin: 0;
            font-size: 2.5rem;
            line-height: 1.1;
            color: #1d2f24;
            letter-spacing: -0.8px;
        }

        .hero-subtitle {
            color: #24362b;
            font-size: 1.05rem;
            line-height: 1.7;
            margin-top: 0.75rem;
            margin-bottom: 1.1rem;
        }

        .top-actions {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-top: 16px;
            margin-bottom: 10px;
        }

        .top-pill {
            display: inline-block;
            background: #dcebdd;
            color: #335340;
            border-radius: 999px;
            padding: 8px 14px;
            font-size: 0.9rem;
            font-weight: 700;
            margin-right: 8px;
            margin-bottom: 8px;
        }

        .info-strip {
            background: rgba(220, 235, 221, 0.65);
            border: 1px solid rgba(60, 90, 69, 0.12);
            border-radius: 16px;
            padding: 14px 16px;
            margin: 14px 0 22px 0;
            color: #335340;
        }

        .section-card {
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid rgba(60, 90, 69, 0.12);
            border-radius: 18px;
            padding: 18px;
            box-shadow: 0 8px 18px rgba(0, 0, 0, 0.04);
            margin-bottom: 16px;
        }

        .section-title {
            font-weight: 700;
            color: #335340;
            margin-bottom: 12px;
            font-size: 1.05rem;
        }

        .decision-box {
            background: #f8fbf8;
            border-left: 4px solid #4a765b;
            padding: 14px 16px;
            border-radius: 10px;
            color: #24362b;
            margin-bottom: 14px;
        }

        .mini-label {
            color: #5e7164;
            font-size: 0.86rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .item-title {
            color: #1d2f24;
            font-weight: 700;
            font-size: 1.02rem;
            margin-bottom: 8px;
        }

        .jira-link a {
            color: #335340 !important;
            font-weight: 700;
            text-decoration: none;
        }

        .small-note {
            color: #5e7164;
            font-size: 0.92rem;
        }

        .stButton button {
            background-color: #4a765b !important;
            color: white !important;
            border-radius: 10px !important;
            border: none !important;
            font-weight: 700 !important;
            padding: 0.7rem 1rem !important;
        }

        .stButton button:hover {
            background-color: #335340 !important;
        }

        div[data-testid="stTextArea"] textarea {
            border-radius: 14px !important;
            border: 1px solid rgba(60, 90, 69, 0.18) !important;
        }

        code {
            white-space: pre-wrap !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_styles()


# ----------------------------
# GENERIC HELPERS
# ----------------------------
def safe_json_load(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Model did not return valid JSON.")

    return json.loads(cleaned[start:end + 1])


def plain_text_from_adf(node: Any) -> str:
    if isinstance(node, dict):
        text = ""
        if node.get("type") == "text":
            text += node.get("text", "")
        for child in node.get("content", []):
            text += plain_text_from_adf(child)
        return text
    if isinstance(node, list):
        return "".join(plain_text_from_adf(item) for item in node)
    return ""


def truncate(text: str, limit: int = 500) -> str:
    if not text:
        return ""
    return text if len(text) <= limit else text[:limit] + "..."


# ----------------------------
# JIRA API
# ----------------------------
def jira_request(
    method: str,
    path: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    url = f"{JIRA_URL}{path}"

    response = requests.request(
        method=method,
        url=url,
        params=params,
        json=json_body,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        auth=(JIRA_EMAIL, JIRA_API_TOKEN),
        timeout=45,
    )

    try:
        result = response.json()
    except Exception:
        result = {"raw_text": response.text}

    return response.status_code, result


def get_project_metadata() -> Tuple[int, Dict[str, Any]]:
    return jira_request("GET", f"/rest/api/3/project/{PROJECT_KEY}")


def get_issue_type_name(project_payload: Dict[str, Any], preferred_names: List[str]) -> Optional[str]:
    available = {
        issue_type.get("name", "").lower(): issue_type.get("name")
        for issue_type in project_payload.get("issueTypes", [])
    }
    for name in preferred_names:
        if name.lower() in available:
            return available[name.lower()]
    return None


def search_issues(jql: str, fields: List[str], max_results: int = 100) -> Tuple[int, Dict[str, Any]]:
    return jira_request(
        "POST",
        "/rest/api/3/search/jql",
        json_body={
            "jql": jql,
            "maxResults": max_results,
            "fields": fields,
        },
    )


def get_existing_epics() -> List[Dict[str, Any]]:
    status, project_payload = get_project_metadata()
    if status != 200:
        return []

    epic_type = get_issue_type_name(project_payload, ["Epic"])
    if not epic_type:
        return []

    status, result = search_issues(
        jql=f'project = {PROJECT_KEY} AND issuetype = "{epic_type}" ORDER BY updated DESC',
        fields=["summary", "description", "status"],
        max_results=100,
    )

    if status != 200:
        return []

    epics: List[Dict[str, Any]] = []
    for issue in result.get("issues", []):
        fields = issue.get("fields", {})
        epics.append(
            {
                "key": issue.get("key"),
                "summary": fields.get("summary", ""),
                "description": truncate(plain_text_from_adf(fields.get("description", {})), 700),
                "status": fields.get("status", {}).get("name", ""),
            }
        )
    return epics


def get_existing_stories_for_epic(epic_key: str) -> List[Dict[str, Any]]:
    # Team-managed Jira generally exposes the parent relationship.
    status, project_payload = get_project_metadata()
    if status != 200:
        return []

    story_type = get_issue_type_name(project_payload, ["Story"])
    task_type = get_issue_type_name(project_payload, ["Task"])

    issue_types = [t for t in [story_type, task_type] if t]
    if not issue_types:
        return []

    quoted_types = ", ".join(f'"{t}"' for t in issue_types)

    status, result = search_issues(
        jql=f"project = {PROJECT_KEY} AND issuetype in ({quoted_types}) ORDER BY updated DESC",
        fields=["summary", "description", "parent", "status"],
        max_results=200,
    )

    if status != 200:
        return []

    stories: List[Dict[str, Any]] = []
    for issue in result.get("issues", []):
        fields = issue.get("fields", {})
        parent = fields.get("parent")
        if parent and parent.get("key") == epic_key:
            stories.append(
                {
                    "key": issue.get("key"),
                    "summary": fields.get("summary", ""),
                    "description": truncate(plain_text_from_adf(fields.get("description", {})), 600),
                    "status": fields.get("status", {}).get("name", ""),
                }
            )
    return stories


# ----------------------------
# ADF DESCRIPTION BUILDERS
# ----------------------------
def adf_paragraph(text: str) -> Dict[str, Any]:
    return {
        "type": "paragraph",
        "content": [{"type": "text", "text": text if text else " "}],
    }


def adf_heading(text: str, level: int = 3) -> Dict[str, Any]:
    return {
        "type": "heading",
        "attrs": {"level": level},
        "content": [{"type": "text", "text": text}],
    }


def adf_bullets(items: List[str]) -> Dict[str, Any]:
    return {
        "type": "bulletList",
        "content": [
            {
                "type": "listItem",
                "content": [
                    {
                        "type": "paragraph",
                        "content": [{"type": "text", "text": item}],
                    }
                ],
            }
            for item in items if item and item.strip()
        ],
    }


def build_adf_description(
    summary_text: Optional[str] = None,
    acceptance_criteria: Optional[List[str]] = None,
    extra_sections: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []

    if summary_text:
        for paragraph in summary_text.split("\n"):
            if paragraph.strip():
                content.append(adf_paragraph(paragraph.strip()))

    if acceptance_criteria:
        content.append(adf_heading("Acceptance Criteria"))
        content.append(adf_bullets(acceptance_criteria))

    if extra_sections:
        for section_title, section_body in extra_sections:
            if section_body and section_body.strip():
                content.append(adf_heading(section_title))
                for paragraph in section_body.split("\n"):
                    if paragraph.strip():
                        content.append(adf_paragraph(paragraph.strip()))

    if not content:
        content.append(adf_paragraph("Generated by AI Jira Planning Assistant"))

    return {
        "version": 1,
        "type": "doc",
        "content": content,
    }


# ----------------------------
# AI DECISION HELPERS
# ----------------------------
def call_json_model(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = response.choices[0].message.content or ""
    return safe_json_load(raw)


def ai_choose_or_create_epic(requirement_text: str, existing_epics: List[Dict[str, Any]]) -> Dict[str, Any]:
    system_prompt = "You are a senior technical program manager making Jira hierarchy decisions. Return only strict JSON."

    user_prompt = f"""
You are deciding whether a new requirement belongs under an existing Jira epic or requires a new epic.

Requirement:
{requirement_text}

Existing epics:
{json.dumps(existing_epics, indent=2)}

Return ONLY JSON in this exact structure:
{{
  "decision": "existing" or "new",
  "reason": "short explanation",
  "epic_key": "existing epic key or null",
  "new_epic": {{
    "title": "string",
    "description": "string"
  }}
}}

Rules:
- Choose "existing" only if there is a clearly strong match.
- Choose "new" if the requirement introduces a meaningfully different initiative.
- If decision is "existing", epic_key must be populated and new_epic must still be present but can be a placeholder draft.
- If decision is "new", epic_key must be null and new_epic must be meaningful.
"""
    return call_json_model(system_prompt, user_prompt)


def ai_plan_within_epic(
    requirement_text: str,
    selected_epic: Dict[str, Any],
    existing_stories: List[Dict[str, Any]],
) -> Dict[str, Any]:
    system_prompt = "You are a senior technical program manager planning work under an existing Jira epic. Return only strict JSON."

    user_prompt = f"""
You are planning work under this existing epic:

Selected epic:
{json.dumps(selected_epic, indent=2)}

New requirement:
{requirement_text}

Existing stories/tasks already under this epic:
{json.dumps(existing_stories, indent=2)}

Return ONLY JSON in this exact structure:
{{
  "story_decision": "existing" or "new",
  "reason": "short explanation",
  "story_key": "existing story key or null",
  "new_story": {{
    "title": "string",
    "description": "string",
    "acceptance_criteria": ["string", "string"]
  }},
  "tasks": [
    {{
      "title": "string",
      "description": "string"
    }}
  ]
}}

Rules:
- Choose "existing" only if one existing story is clearly the best fit.
- Choose "new" if this should be a separate story under the same epic.
- Always return 0 to 4 tasks.
- Acceptance criteria should be concrete and testable.
"""
    return call_json_model(system_prompt, user_prompt)


def ai_plan_new_hierarchy(requirement_text: str) -> Dict[str, Any]:
    system_prompt = "You are a senior technical program manager creating Jira hierarchy proposals. Return only strict JSON."

    user_prompt = f"""
Create a clean Jira hierarchy from this messy requirement:

Requirement:
{requirement_text}

Return ONLY JSON in this exact structure:
{{
  "epic": {{
    "title": "string",
    "description": "string"
  }},
  "story": {{
    "title": "string",
    "description": "string",
    "acceptance_criteria": ["string", "string"]
  }},
  "tasks": [
    {{
      "title": "string",
      "description": "string"
    }}
  ]
}}

Rules:
- Create exactly 1 epic
- Create exactly 1 primary story
- Create 1 to 4 supporting tasks
- The story should represent the most sensible first slice of work
- Acceptance criteria should be testable
"""
    return call_json_model(system_prompt, user_prompt)


def generate_full_plan(requirement_text: str) -> Dict[str, Any]:
    existing_epics = get_existing_epics()

    epic_decision = ai_choose_or_create_epic(requirement_text, existing_epics)

    if epic_decision.get("decision") == "existing" and epic_decision.get("epic_key"):
        chosen_epic_key = epic_decision["epic_key"]
        selected_epic = next((epic for epic in existing_epics if epic["key"] == chosen_epic_key), None)

        if not selected_epic:
            # Fallback to new if AI returns a bad key
            new_hierarchy = ai_plan_new_hierarchy(requirement_text)
            return {
                "mode": "new_epic",
                "epic_decision": epic_decision,
                "selected_epic": None,
                "existing_epics": existing_epics,
                "existing_stories": [],
                "plan": new_hierarchy,
            }

        existing_stories = get_existing_stories_for_epic(chosen_epic_key)
        inside_plan = ai_plan_within_epic(requirement_text, selected_epic, existing_stories)

        return {
            "mode": "existing_epic",
            "epic_decision": epic_decision,
            "selected_epic": selected_epic,
            "existing_epics": existing_epics,
            "existing_stories": existing_stories,
            "inside_plan": inside_plan,
        }

    new_hierarchy = ai_plan_new_hierarchy(requirement_text)
    return {
        "mode": "new_epic",
        "epic_decision": epic_decision,
        "selected_epic": None,
        "existing_epics": existing_epics,
        "existing_stories": [],
        "plan": new_hierarchy,
    }


# ----------------------------
# JIRA CREATION
# ----------------------------
def create_jira_issue(
    summary: str,
    description_adf: Dict[str, Any],
    issue_type_name: str,
    parent_key: Optional[str] = None,
) -> Tuple[int, Dict[str, Any]]:
    fields: Dict[str, Any] = {
        "project": {"key": PROJECT_KEY},
        "summary": summary,
        "description": description_adf,
        "issuetype": {"name": issue_type_name},
    }

    if parent_key:
        fields["parent"] = {"key": parent_key}

    return jira_request(
        "POST",
        "/rest/api/3/issue",
        json_body={"fields": fields},
    )


def create_items_from_plan(plan_payload: Dict[str, Any]) -> Dict[str, Any]:
    status, project_payload = get_project_metadata()
    if status != 200:
        return {
            "success": False,
            "message": f"Could not load Jira project metadata. Status {status}",
            "details": project_payload,
        }

    epic_type = get_issue_type_name(project_payload, ["Epic"])
    story_type = get_issue_type_name(project_payload, ["Story"])
    task_type = get_issue_type_name(project_payload, ["Task"])
    subtask_type = get_issue_type_name(project_payload, ["Sub-task", "Subtask"])

    if not epic_type:
        return {"success": False, "message": "Epic issue type not found in Jira project.", "details": {}}
    if not story_type:
        return {"success": False, "message": "Story issue type not found in Jira project.", "details": {}}

    created_items: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    mode = plan_payload.get("mode")
    epic_key: Optional[str] = None
    story_key: Optional[str] = None

    if mode == "new_epic":
        hierarchy = plan_payload["plan"]

        epic_status, epic_result = create_jira_issue(
            summary=hierarchy["epic"]["title"],
            description_adf=build_adf_description(summary_text=hierarchy["epic"]["description"]),
            issue_type_name=epic_type,
        )
        if epic_status != 201:
            return {
                "success": False,
                "message": f"Epic creation failed. Status {epic_status}",
                "details": epic_result,
            }

        epic_key = epic_result.get("key")
        created_items.append({"type": epic_type, "key": epic_key, "title": hierarchy["epic"]["title"]})

        story_status, story_result = create_jira_issue(
            summary=hierarchy["story"]["title"],
            description_adf=build_adf_description(
                summary_text=hierarchy["story"]["description"],
                acceptance_criteria=hierarchy["story"].get("acceptance_criteria", []),
            ),
            issue_type_name=story_type,
            parent_key=epic_key,
        )
        if story_status != 201:
            errors.append(
                {
                    "type": story_type,
                    "title": hierarchy["story"]["title"],
                    "status": story_status,
                    "details": story_result,
                }
            )
        else:
            story_key = story_result.get("key")
            created_items.append({"type": story_type, "key": story_key, "title": hierarchy["story"]["title"]})

        for task in hierarchy.get("tasks", []):
            if story_key and subtask_type:
                task_issue_type = subtask_type
                parent_key = story_key
            elif epic_key and task_type:
                task_issue_type = task_type
                parent_key = epic_key
            else:
                errors.append(
                    {
                        "type": "Task",
                        "title": task["title"],
                        "status": 0,
                        "details": {"message": "No suitable Task/Sub-task issue type found."},
                    }
                )
                continue

            task_status, task_result = create_jira_issue(
                summary=task["title"],
                description_adf=build_adf_description(
                    summary_text=task["description"],
                    extra_sections=[
                        ("Context", f"Generated from requirement planning flow for epic {epic_key}.")
                    ],
                ),
                issue_type_name=task_issue_type,
                parent_key=parent_key,
            )

            if task_status == 201:
                created_items.append(
                    {"type": task_issue_type, "key": task_result.get("key"), "title": task["title"]}
                )
            else:
                errors.append(
                    {
                        "type": task_issue_type,
                        "title": task["title"],
                        "status": task_status,
                        "details": task_result,
                    }
                )

    elif mode == "existing_epic":
        selected_epic = plan_payload["selected_epic"]
        inside_plan = plan_payload["inside_plan"]
        epic_key = selected_epic["key"]

        created_items.append({"type": "Existing Epic", "key": epic_key, "title": selected_epic["summary"]})

        if inside_plan.get("story_decision") == "existing" and inside_plan.get("story_key"):
            story_key = inside_plan["story_key"]
            existing_story = next(
                (
                    story
                    for story in plan_payload.get("existing_stories", [])
                    if story["key"] == story_key
                ),
                None,
            )
            created_items.append(
                {
                    "type": "Existing Story",
                    "key": story_key,
                    "title": existing_story["summary"] if existing_story else story_key,
                }
            )
        else:
            new_story = inside_plan["new_story"]
            story_status, story_result = create_jira_issue(
                summary=new_story["title"],
                description_adf=build_adf_description(
                    summary_text=new_story["description"],
                    acceptance_criteria=new_story.get("acceptance_criteria", []),
                ),
                issue_type_name=story_type,
                parent_key=epic_key,
            )

            if story_status != 201:
                errors.append(
                    {
                        "type": story_type,
                        "title": new_story["title"],
                        "status": story_status,
                        "details": story_result,
                    }
                )
            else:
                story_key = story_result.get("key")
                created_items.append({"type": story_type, "key": story_key, "title": new_story["title"]})

        for task in inside_plan.get("tasks", []):
            if story_key and subtask_type:
                task_issue_type = subtask_type
                parent_key = story_key
            elif epic_key and task_type:
                task_issue_type = task_type
                parent_key = epic_key
            else:
                errors.append(
                    {
                        "type": "Task",
                        "title": task["title"],
                        "status": 0,
                        "details": {"message": "No suitable Task/Sub-task issue type found."},
                    }
                )
                continue

            task_status, task_result = create_jira_issue(
                summary=task["title"],
                description_adf=build_adf_description(
                    summary_text=task["description"],
                    extra_sections=[
                        ("Context", f"Generated under epic {epic_key}"),
                        ("Story Context", f"Associated story: {story_key}" if story_key else "No story key available"),
                    ],
                ),
                issue_type_name=task_issue_type,
                parent_key=parent_key,
            )

            if task_status == 201:
                created_items.append(
                    {"type": task_issue_type, "key": task_result.get("key"), "title": task["title"]}
                )
            else:
                errors.append(
                    {
                        "type": task_issue_type,
                        "title": task["title"],
                        "status": task_status,
                        "details": task_result,
                    }
                )
    else:
        return {"success": False, "message": "Unknown planning mode.", "details": plan_payload}

    return {
        "success": len(errors) == 0,
        "message": "Created successfully." if len(errors) == 0 else "Completed with some issues.",
        "created_items": created_items,
        "errors": errors,
    }


# ----------------------------
# RENDER HELPERS
# ----------------------------
def render_plan(plan_payload: Dict[str, Any]) -> None:
    mode = plan_payload.get("mode")

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>AI Decision Summary</div>", unsafe_allow_html=True)

    if mode == "existing_epic":
        epic_decision = plan_payload["epic_decision"]
        selected_epic = plan_payload["selected_epic"]
        inside_plan = plan_payload["inside_plan"]

        st.markdown(
            f"""
            <div class='decision-box'>
                <strong>Epic decision:</strong> Use existing epic <strong>{selected_epic['key']} — {selected_epic['summary']}</strong><br>
                <strong>Why:</strong> {epic_decision.get('reason', '')}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if inside_plan.get("story_decision") == "existing":
            story_key = inside_plan.get("story_key", "")
            existing_story = next(
                (
                    s
                    for s in plan_payload.get("existing_stories", [])
                    if s["key"] == story_key
                ),
                None,
            )
            story_label = f"{existing_story['key']} — {existing_story['summary']}" if existing_story else story_key
            st.markdown(
                f"""
                <div class='decision-box'>
                    <strong>Story decision:</strong> Use existing story <strong>{story_label}</strong><br>
                    <strong>Why:</strong> {inside_plan.get('reason', '')}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            new_story = inside_plan.get("new_story", {})
            st.markdown(
                f"""
                <div class='decision-box'>
                    <strong>Story decision:</strong> Create a new story under <strong>{selected_epic['key']}</strong><br>
                    <strong>Why:</strong> {inside_plan.get('reason', '')}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(f"**New Story:** {new_story.get('title', '')}")
            st.write(new_story.get("description", ""))
            ac = new_story.get("acceptance_criteria", [])
            if ac:
                st.write("**Acceptance Criteria**")
                for item in ac:
                    st.write(f"- {item}")

        tasks = inside_plan.get("tasks", [])
        if tasks:
            st.write("**Tasks to create**")
            for task in tasks:
                st.write(f"- {task.get('title', '')}")
    else:
        epic = plan_payload["plan"]["epic"]
        story = plan_payload["plan"]["story"]
        tasks = plan_payload["plan"].get("tasks", [])

        st.markdown(
            f"""
            <div class='decision-box'>
                <strong>Epic decision:</strong> Create a brand new epic<br>
                <strong>Why:</strong> {plan_payload['epic_decision'].get('reason', '')}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**New Epic**")
        st.write(f"**{epic.get('title', '')}**")
        st.write(epic.get("description", ""))

        st.markdown("**Primary Story**")
        st.write(f"**{story.get('title', '')}**")
        st.write(story.get("description", ""))

        ac = story.get("acceptance_criteria", [])
        if ac:
            st.write("**Acceptance Criteria**")
            for item in ac:
                st.write(f"- {item}")

        if tasks:
            st.write("**Tasks to create**")
            for task in tasks:
                st.write(f"- {task.get('title', '')}")

    st.markdown("</div>", unsafe_allow_html=True)


def render_existing_context(plan_payload: Dict[str, Any]) -> None:
    epics = plan_payload.get("existing_epics", [])
    stories = plan_payload.get("existing_stories", [])

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Existing Epics Considered</div>", unsafe_allow_html=True)
        if epics:
            for epic in epics[:10]:
                st.markdown(f"**{epic['key']} — {epic['summary']}**")
                if epic.get("description"):
                    st.write(epic["description"])
                st.write("---")
        else:
            st.write("No existing epics found.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Existing Stories Considered</div>", unsafe_allow_html=True)
        if stories:
            for story in stories[:10]:
                st.markdown(f"**{story['key']} — {story['summary']}**")
                if story.get("description"):
                    st.write(story["description"])
                st.write("---")
        else:
            st.write("No existing stories were used for this run.")
        st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------
# UI
# ----------------------------
st.markdown("<div class='page-card'>", unsafe_allow_html=True)

st.markdown("<h1 class='hero-title'>AI Jira Planning Assistant</h1>", unsafe_allow_html=True)
st.markdown(
    """
    <div class='hero-subtitle'>
        Paste messy requirements, notes, or rough ideas. The app will review your existing Jira epics,
        look under the best matching epic for existing stories, and then make a logical planning decision
        before creating work items in Jira.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class='top-actions'>
        <span class='top-pill'>Project Key: {PROJECT_KEY}</span>
        <span class='top-pill'>AI Model: {MODEL_NAME}</span>
        <span class='top-pill'>Epic + Story Reuse Enabled</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if PROJECT_LINK:
    st.markdown(
        f"""
        <div class='info-strip jira-link'>
            Jira project: <a href="{PROJECT_LINK}" target="_blank">{PROJECT_LINK}</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("Connection details", expanded=False):
    st.write(f"**Jira URL loaded:** {'Yes' if JIRA_URL else 'No'}")
    st.write(f"**Jira email loaded:** {'Yes' if JIRA_EMAIL else 'No'}")
    st.write(f"**Jira token loaded:** {'Yes' if JIRA_API_TOKEN else 'No'}")
    st.write(f"**Project key:** {PROJECT_KEY}")

requirement_text = st.text_area(
    "Paste messy requirements here",
    height=220,
    placeholder="Example: Users are complaining about login issues. Password reset is unreliable, mobile login is unstable, and we need better monitoring and error handling...",
)

col_a, col_b = st.columns([1, 1])

with col_a:
    if st.button("Generate Plan"):
        if not requirement_text.strip():
            st.error("Please paste some requirements first.")
        else:
            try:
                with st.spinner("Reviewing Jira epics, stories, and generating a plan..."):
                    plan_payload = generate_full_plan(requirement_text)
                    st.session_state["plan_payload"] = plan_payload
                    st.session_state["requirement_text"] = requirement_text
                st.success("Plan generated.")
            except Exception as exc:
                st.error(f"Plan generation failed: {exc}")

with col_b:
    if st.button("Clear"):
        st.session_state.pop("plan_payload", None)
        st.session_state.pop("requirement_text", None)
        st.rerun()

if "plan_payload" in st.session_state:
    render_plan(st.session_state["plan_payload"])
    render_existing_context(st.session_state["plan_payload"])

    with st.expander("Raw Plan JSON", expanded=False):
        st.code(json.dumps(st.session_state["plan_payload"], indent=2), language="json")

    if st.button("Create in Jira"):
        try:
            with st.spinner("Creating work items in Jira..."):
                result = create_items_from_plan(st.session_state["plan_payload"])

            if result.get("success"):
                st.success("Work items created in Jira.")
            else:
                st.warning(result.get("message", "Completed with issues."))

            if result.get("created_items"):
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>Created / Used Items</div>", unsafe_allow_html=True)
                for item in result["created_items"]:
                    issue_key = item.get("key", "")
                    title = item.get("title", "")
                    if issue_key and JIRA_URL:
                        issue_url = f"{JIRA_URL}/browse/{issue_key}"
                        st.markdown(f"- **{item['type']}**: [{issue_key}]({issue_url}) — {title}")
                    else:
                        st.markdown(f"- **{item['type']}**: {title}")
                st.markdown("</div>", unsafe_allow_html=True)

            if result.get("errors"):
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>Errors</div>", unsafe_allow_html=True)
                for err in result["errors"]:
                    st.error(f"{err['type']} failed: {err['title']} (status {err['status']})")
                    st.write(err["details"])
                st.markdown("</div>", unsafe_allow_html=True)

            if result.get("details"):
                st.write(result["details"])

        except Exception as exc:
            st.error(f"Jira creation failed: {exc}")

st.markdown(
    """
    <div class='small-note'>
        Notes: This version intelligently reuses existing epics and stories when there is a strong match.
        If your Jira configuration differs, the app will now show the real error instead of pretending everything worked.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("</div>", unsafe_allow_html=True)