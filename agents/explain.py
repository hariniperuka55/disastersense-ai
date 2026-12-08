"""
Explain agent: writes a short plain-language briefing about one run.
Tries, in order:  cloud model (key + internet)  ->  Ollama (on this laptop)  ->  built-in template.
The numbers and actions always come from the system. The AI model only puts them into words.
"""
import os

import requests
from dotenv import load_dotenv

from agents.network import is_online

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CLOUD_URL = os.getenv("CLOUD_URL", "https://api.anthropic.com/v1/messages")
CLOUD_MODEL = os.getenv("CLOUD_MODEL", "claude-haiku-5-5")

SYSTEM_PROMPT = (
    "You help a flood-response coordinator. Write a briefing of at most 5 short sentences "
    "in simple English. Use ONLY the facts given. Do not invent numbers, places or advice. "
    "Start with the most urgent zone. End with what needs a human decision."
)


# ---------- the facts (always from the system, never from the AI) ----------
def facts_from(summary):
    lines = [f"Hour {summary['hour']} of the simulation."]
    for z in summary["zones"][:5]:                        # already sorted, most urgent first
        lines.append(f"- {z['name']}: flood chance {round(z['flood_prob'] * 100)}%, "
                     f"action {z['action']}. {z['reason']}")
    sh = summary["shelters"]
    lines.append(f"Shelter beds: {sh['placed']} of {sh['need']} people placed.")
    lines.append(f"Boats sent: {len(summary['boats'])}. Volunteer tasks filled: "
                 f"{len(summary['volunteers']['matched'])}, unfilled: "
                 f"{len(summary['volunteers']['unfilled'])}.")
    for i in summary["issues"]:
        if not i["fixable"]:
            lines.append(f"Needs a human: {i['zone']} - {i['detail']}")
    return "\n".join(lines)


def template_briefing(summary):
    """Works with no AI and no internet at all."""
    evac = [z["name"] for z in summary["zones"] if z["action"] == "Evacuate"]
    warn = [z["name"] for z in summary["zones"] if z["action"] in ("Alert", "Pre-position")]
    parts = []
    if evac:
        parts.append(f"Evacuate {', '.join(evac)} now (a human must approve).")
    if warn:
        parts.append(f"Warn {', '.join(warn)}.")
    if not evac and not warn:
        parts.append("No zone needs action. Keep monitoring.")
    sh = summary["shelters"]
    if sh["need"] > sh["placed"]:
        parts.append(f"{sh['need'] - sh['placed']} people have no shelter bed.")
    for i in summary["issues"]:
        if not i["fixable"] and i["kind"] != "shelter_shortfall":
            parts.append(f"{i['zone']}: {i['detail']}.")
    return " ".join(parts)


# ---------- Ollama (on this laptop, works offline) ----------
def ollama_model():
    """Returns the model to use, or None if Ollama is not running / has no chat model."""
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=1.5).json().get("models", [])
    except (requests.RequestException, ValueError):
        return None
    names = [m["name"] for m in tags if "embed" not in m["name"].lower()]
    wanted = os.getenv("OLLAMA_MODEL")
    if wanted:
        return wanted if wanted in names else None
    return names[0] if names else None


def ask_ollama(model, facts):
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=120, json={
        "model": model, "stream": False,
        "options": {"temperature": 0.2, "num_predict": 220},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": facts}]})
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


# ---------- cloud model (needs internet and a key) ----------
def cloud_ready():
    return bool(os.getenv("ANTHROPIC_API_KEY")) and is_online()


def ask_cloud(facts):
    r = requests.post(CLOUD_URL, timeout=30, headers={
        "x-api-key": os.getenv("ANTHROPIC_API_KEY"),
        "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": CLOUD_MODEL, "max_tokens": 300, "system": SYSTEM_PROMPT,
              "messages": [{"role": "user", "content": facts}]})
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json()["content"]).strip()


def llm_status():
    """A short label for the dashboard."""
    if cloud_ready():
        return f"cloud ({CLOUD_MODEL})"
    model = ollama_model()
    return f"ollama ({model})" if model else "built-in template"


def explain(summary):
    """Returns {"text": ..., "source": ..., "notes": [...]}."""
    facts, notes = facts_from(summary), []
    if cloud_ready():
        try:
            return {"text": ask_cloud(facts), "source": f"cloud ({CLOUD_MODEL})", "notes": notes}
        except Exception as e:
            notes.append(f"cloud failed: {type(e).__name__}")
    else:
        notes.append("cloud skipped (no key or no internet)")
    model = ollama_model()
    if model:
        try:
            return {"text": ask_ollama(model, facts), "source": f"ollama ({model})", "notes": notes}
        except Exception as e:
            notes.append(f"ollama failed: {type(e).__name__}")
    else:
        notes.append("ollama not running or no chat model installed")
    return {"text": template_briefing(summary), "source": "built-in template", "notes": notes}