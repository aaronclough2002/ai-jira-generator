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
MODEL_NAME = "gpt-4o-mini"

if not OPENAI_API_KEY:
    raise ValueError("Missing OPENAI_API_KEY in environment.")
if not JIRA_URL or not JIRA_EMAIL or not JIRA_API_TOKEN:
    raise ValueError("Missing one or more Jira environment variables.")

PROJECT_LINK = f"{JIRA_URL}/jira/software/projects/{PROJECT_KEY}/summary"

client = OpenAI(api_key=OPENAI_API_KEY)

st.set_page_config(
    page_title="AI Jira Planning Assistant",
    page_icon="🟩",
    layout="wide",
)

# ----------------------------
# STYLES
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
            line-height: 1.75;
            margin-top: 0.85rem;
            margin-bottom: 1.2rem;
        }

        .info-strip {
            background: rgba(220, 235, 221, 0.65);
            border: 1px solid rgba(60, 90, 69, 0.12);
            border-radius: 16px;
            padding: 14px 16px;
            margin: 10px 0 24px 0;
            color: #335340;
        }

        .jira-link a {
            color: #335340 !important;
            font-weight: 700;
            text-decoration: none;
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

        .mini-label {
            color: #5e7164;
            font-size: 0.83rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 700;
            margin-bottom: 6px;
        }

        .decision-box {
            background: #f8fbf8;
            border-left: 4px solid #4a765b;
            padding: 14px 16px;
            border-radius: 10px;
            color: #24362b;
            margin-bottom: 14px;
        }

        .item-title {
            color: #1d2f24;
            font-weight: 700;
            font-size: 1.02rem;
            margin-bottom: 8px;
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
            padding: 0.72rem 1rem !important;
        }

        .stButton button:hover {
            background-color: #335340 !important;
        }

        div[data-testid="stTextArea"] textarea {
            border-radius: 14px !important;
            border: 1px solid rgba(60, 90, 69, 0.18) !important;
            box-shadow: none !important;
        }

        div[data-testid="stTextArea"] textarea:focus {
            border: 1px solid #4a765b !important;
            box-shadow: 0 0 0 1px #4a765b !important;
            outline: none !important;
        }

        div[data-testid="stTextArea"] {
            border: none !important;
            box-shadow: none !important;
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


def chunks(lst: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    return [lst[i:i + size] for i in range(0, len(lst), size)]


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
# ADF BUILDERS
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
# AI HELPERS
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


def decompose_requirement(requirement_text: str) -> Dict[str, Any]:
    system_prompt = "You are a senior technical program manager decomposing messy requirements into independent work items. Return only strict JSON."

    user_prompt = f"""
Break the messy requirement below into independent work items.

Requirement:
{requirement_text}

Return ONLY JSON in this exact structure:
{{
  "work_items": [
    {{
      "title": "string",
      "description": "string",
      "reason": "short explanation of why this is its own item"
    }}
  ]
}}

Rules:
- Separate unrelated initiatives
- Keep related details together
- Do not merge API integrations with password reset work unless they are clearly the same initiative
- Produce between 1 and 8 work items
- Titles should be concise and professional
"""
    return call_json_model(system_prompt, user_prompt)


def ai_choose_or_create_epic(work_item: Dict[str, Any], existing_epics: List[Dict[str, Any]]) -> Dict[str, Any]:
    system_prompt = "You are a senior technical program manager making Jira epic decisions. Return only strict JSON."

    user_prompt = f"""
You are deciding whether this work item belongs under an existing Jira epic or requires a new epic.

Work item:
{json.dumps(work_item, indent=2)}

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
- Choose "existing" only if there is a clearly strong match
- If a work item obviously maps to an existing epic, use that epic
- Choose "new" if the work item is meaningfully different from existing epics
"""
    return call_json_model(system_prompt, user_prompt)


def ai_choose_or_create_story(
    work_item: Dict[str, Any],
    selected_epic: Dict[str, Any],
    existing_stories: List[Dict[str, Any]],
) -> Dict[str, Any]:
    system_prompt = "You are a senior technical program manager making Jira story decisions. Return only strict JSON."

    user_prompt = f"""
You are deciding whether this work item belongs under an existing story/task within a selected epic or requires a new story.

Work item:
{json.dumps(work_item, indent=2)}

Selected epic:
{json.dumps(selected_epic, indent=2)}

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
- Choose "existing" only if one existing story/task is clearly the best fit
- If there is already a password reset story and this item is clearly password reset work, choose the existing story
- Create a new story only when the work item is distinct from existing stories/tasks
- Create 0 to 3 tasks
- Acceptance criteria should be testable
"""
    return call_json_model(system_prompt, user_prompt)


def ai_plan_for_new_epic(work_item: Dict[str, Any]) -> Dict[str, Any]:
    system_prompt = "You are a senior technical program manager creating Jira planning structures. Return only strict JSON."

    user_prompt = f"""
Create a Jira structure for this work item.

Work item:
{json.dumps(work_item, indent=2)}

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
- Create 0 to 3 tasks
- The story should be the most sensible first slice of work
"""
    return call_json_model(system_prompt, user_prompt)


def generate_full_plan(requirement_text: str) -> Dict[str, Any]:
    existing_epics = get_existing_epics()
    decomposition = decompose_requirement(requirement_text)
    work_items = decomposition.get("work_items", [])

    plan_items: List[Dict[str, Any]] = []

    for item in work_items:
        epic_decision = ai_choose_or_create_epic(item, existing_epics)

        if epic_decision.get("decision") == "existing" and epic_decision.get("epic_key"):
            chosen_epic_key = epic_decision["epic_key"]
            selected_epic = next((epic for epic in existing_epics if epic["key"] == chosen_epic_key), None)

            if not selected_epic:
                new_plan = ai_plan_for_new_epic(item)
                plan_items.append(
                    {
                        "work_item": item,
                        "mode": "new_epic",
                        "epic_decision": epic_decision,
                        "selected_epic": None,
                        "existing_stories": [],
                        "plan": new_plan,
                    }
                )
                continue

            existing_stories = get_existing_stories_for_epic(chosen_epic_key)
            story_plan = ai_choose_or_create_story(item, selected_epic, existing_stories)

            plan_items.append(
                {
                    "work_item": item,
                    "mode": "existing_epic",
                    "epic_decision": epic_decision,
                    "selected_epic": selected_epic,
                    "existing_stories": existing_stories,
                    "story_plan": story_plan,
                }
            )
        else:
            new_plan = ai_plan_for_new_epic(item)
            plan_items.append(
                {
                    "work_item": item,
                    "mode": "new_epic",
                    "epic_decision": epic_decision,
                    "selected_epic": None,
                    "existing_stories": [],
                    "plan": new_plan,
                }
            )

    return {
        "decomposition": decomposition,
        "existing_epics": existing_epics,
        "plan_items": plan_items,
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
    created_epics_by_title: Dict[str, str] = {}

    for item_plan in plan_payload.get("plan_items", []):
        work_item = item_plan["work_item"]
        mode = item_plan["mode"]

        epic_key: Optional[str] = None
        story_key: Optional[str] = None

        if mode == "new_epic":
            hierarchy = item_plan["plan"]
            epic_title = hierarchy["epic"]["title"]

            if epic_title in created_epics_by_title:
                epic_key = created_epics_by_title[epic_title]
                created_items.append(
                    {
                        "type": "Reused New Epic",
                        "key": epic_key,
                        "title": epic_title,
                    }
                )
            else:
                epic_status, epic_result = create_jira_issue(
                    summary=epic_title,
                    description_adf=build_adf_description(
                        summary_text=hierarchy["epic"]["description"]
                    ),
                    issue_type_name=epic_type,
                )
                if epic_status != 201:
                    errors.append(
                        {
                            "type": epic_type,
                            "title": epic_title,
                            "status": epic_status,
                            "details": epic_result,
                        }
                    )
                    continue

                epic_key = epic_result.get("key")
                created_epics_by_title[epic_title] = epic_key
                created_items.append({"type": epic_type, "key": epic_key, "title": epic_title})

            story_status, story_result = create_jira_issue(
                summary=hierarchy["story"]["title"],
                description_adf=build_adf_description(
                    summary_text=hierarchy["story"]["description"],
                    acceptance_criteria=hierarchy["story"].get("acceptance_criteria", []),
                    extra_sections=[("Source Work Item", work_item["title"])],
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
                continue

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
                        extra_sections=[("Source Work Item", work_item["title"])],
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
            selected_epic = item_plan["selected_epic"]
            story_plan = item_plan["story_plan"]
            epic_key = selected_epic["key"]

            created_items.append(
                {
                    "type": "Existing Epic",
                    "key": epic_key,
                    "title": selected_epic["summary"],
                }
            )

            if story_plan.get("story_decision") == "existing" and story_plan.get("story_key"):
                story_key = story_plan["story_key"]
                existing_story = next(
                    (
                        s for s in item_plan.get("existing_stories", [])
                        if s["key"] == story_key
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
                new_story = story_plan["new_story"]
                story_status, story_result = create_jira_issue(
                    summary=new_story["title"],
                    description_adf=build_adf_description(
                        summary_text=new_story["description"],
                        acceptance_criteria=new_story.get("acceptance_criteria", []),
                        extra_sections=[("Source Work Item", work_item["title"])],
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
                    continue

                story_key = story_result.get("key")
                created_items.append({"type": story_type, "key": story_key, "title": new_story["title"]})

            for task in story_plan.get("tasks", []):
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
                        extra_sections=[("Source Work Item", work_item["title"])],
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

    return {
        "success": len(errors) == 0,
        "message": "Created successfully." if len(errors) == 0 else "Completed with some issues.",
        "created_items": created_items,
        "errors": errors,
    }


# ----------------------------
# RENDER HELPERS
# ----------------------------
def render_work_item_plan(item_plan: Dict[str, Any], index: int) -> None:
    work_item = item_plan["work_item"]
    mode = item_plan["mode"]

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown(f"<div class='mini-label'>Work Item {index}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='item-title'>{work_item.get('title', '')}</div>", unsafe_allow_html=True)
    st.write(work_item.get("description", ""))

    if mode == "existing_epic":
        selected_epic = item_plan["selected_epic"]
        story_plan = item_plan["story_plan"]

        st.markdown(
            f"""
            <div class='decision-box'>
                <strong>Epic decision:</strong> Use existing epic <strong>{selected_epic['key']} — {selected_epic['summary']}</strong><br>
                <strong>Why:</strong> {item_plan['epic_decision'].get('reason', '')}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if story_plan.get("story_decision") == "existing":
            story_key = story_plan.get("story_key", "")
            existing_story = next(
                (
                    s for s in item_plan.get("existing_stories", [])
                    if s["key"] == story_key
                ),
                None,
            )
            story_label = f"{existing_story['key']} — {existing_story['summary']}" if existing_story else story_key
            st.markdown(
                f"""
                <div class='decision-box'>
                    <strong>Story decision:</strong> Reuse existing story <strong>{story_label}</strong><br>
                    <strong>Why:</strong> {story_plan.get('reason', '')}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            new_story = story_plan.get("new_story", {})
            st.markdown(
                f"""
                <div class='decision-box'>
                    <strong>Story decision:</strong> Create a new story under <strong>{selected_epic['key']}</strong><br>
                    <strong>Why:</strong> {story_plan.get('reason', '')}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write(f"**New Story:** {new_story.get('title', '')}")
            st.write(new_story.get("description", ""))
            for ac in new_story.get("acceptance_criteria", []):
                st.write(f"- {ac}")

        if story_plan.get("tasks"):
            st.write("**Tasks to create**")
            for task in story_plan["tasks"]:
                st.write(f"- {task.get('title', '')}")

    else:
        hierarchy = item_plan["plan"]

        st.markdown(
            f"""
            <div class='decision-box'>
                <strong>Epic decision:</strong> Create a new epic<br>
                <strong>Why:</strong> {item_plan['epic_decision'].get('reason', '')}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write(f"**New Epic:** {hierarchy['epic'].get('title', '')}")
        st.write(hierarchy["epic"].get("description", ""))

        st.write(f"**Primary Story:** {hierarchy['story'].get('title', '')}")
        st.write(hierarchy["story"].get("description", ""))
        for ac in hierarchy["story"].get("acceptance_criteria", []):
            st.write(f"- {ac}")

        if hierarchy.get("tasks"):
            st.write("**Tasks to create**")
            for task in hierarchy["tasks"]:
                st.write(f"- {task.get('title', '')}")

    st.markdown("</div>", unsafe_allow_html=True)


def render_context_sections(plan_payload: Dict[str, Any]) -> None:
    epics = plan_payload.get("existing_epics", [])
    plan_items = plan_payload.get("plan_items", [])

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Existing Epics Considered</div>", unsafe_allow_html=True)
    if epics:
        for batch in chunks(epics[:12], 3):
            cols = st.columns(len(batch))
            for col, epic in zip(cols, batch):
                with col:
                    st.write(f"**{epic['key']} — {epic['summary']}**")
                    if epic.get("description"):
                        st.write(epic["description"])
                    if epic.get("status"):
                        st.write(f"Status: {epic['status']}")
    else:
        st.write("No existing epics found.")
    st.markdown("</div>", unsafe_allow_html=True)

    for idx, item_plan in enumerate(plan_items, start=1):
        if item_plan["mode"] == "existing_epic" and item_plan.get("existing_stories"):
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.markdown(f"<div class='section-title'>Existing Stories Considered for Work Item {idx}</div>", unsafe_allow_html=True)
            for story in item_plan["existing_stories"][:10]:
                st.write(f"**{story['key']} — {story['summary']}**")
                if story.get("description"):
                    st.write(story["description"])
                st.write("---")
            st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------
# UI
# ----------------------------
st.markdown("<div class='page-card'>", unsafe_allow_html=True)

st.markdown("<h1 class='hero-title'>AI Jira Planning Assistant</h1>", unsafe_allow_html=True)
st.markdown(
    """
    <div class='hero-subtitle'>
        Paste messy notes, rough requirements, or mixed ramblings. The app first breaks them into separate work items,
        then checks Jira for existing epics and existing stories before deciding what should be reused and what should be created.
    </div>
    """,
    unsafe_allow_html=True,
)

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
    height=240,
    placeholder="Example: Need to improve password reset flow. Unrelated to that, we also need Twilio SMS integration, accounting downstream APIs, and a tooltip for login stabilization...",
)

col1, col2 = st.columns([1, 1])

with col1:
    if st.button("Generate Plan"):
        if not requirement_text.strip():
            st.error("Please paste some requirements first.")
        else:
            try:
                with st.spinner("Breaking down requirements, reviewing Jira, and building a plan..."):
                    plan_payload = generate_full_plan(requirement_text)
                    st.session_state["plan_payload"] = plan_payload
                st.success("Plan generated.")
            except Exception as exc:
                st.error(f"Plan generation failed: {exc}")

with col2:
    if st.button("Clear"):
        st.session_state.pop("plan_payload", None)
        st.rerun()

if "plan_payload" in st.session_state:
    decomposition = st.session_state["plan_payload"].get("decomposition", {})

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Decomposed Work Items</div>", unsafe_allow_html=True)
    for idx, item in enumerate(decomposition.get("work_items", []), start=1):
        st.write(f"**{idx}. {item.get('title', '')}**")
        st.write(item.get("description", ""))
        if item.get("reason"):
            st.write(f"_Why separate:_ {item['reason']}")
        st.write("---")
    st.markdown("</div>", unsafe_allow_html=True)

    for idx, item_plan in enumerate(st.session_state["plan_payload"].get("plan_items", []), start=1):
        render_work_item_plan(item_plan, idx)

    render_context_sections(st.session_state["plan_payload"])

    with st.expander("Raw Plan JSON", expanded=False):
        st.code(json.dumps(st.session_state["plan_payload"], indent=2), language="json")

    if st.button("Create in Jira"):
        try:
            with st.spinner("Creating work items in Jira..."):
                result = create_items_from_plan(st.session_state["plan_payload"])

            if result.get("success"):
                st.success("Work items created in Jira.")
            else:
                st.warning(result.get("message", "Completed with some issues."))

            if result.get("created_items"):
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>Created / Reused Items</div>", unsafe_allow_html=True)
                for item in result["created_items"]:
                    issue_key = item.get("key", "")
                    title = item.get("title", "")
                    if issue_key:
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
        This version separates unrelated work first, then checks for existing epics and stories before creating anything new.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("</div>", unsafe_allow_html=True)