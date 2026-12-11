# Imports
import os
import re
import sys
import uuid
import base64
import io
import random
import shutil
import subprocess
import requests
import hashlib
import pandas as pd
from datasets import load_dataset
from docx import Document
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
from datetime import datetime
from threading import Thread, Lock
import uvicorn
import json
import time
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Optional, Union

# Constants
OLLAMA_URL = "http://localhost:11434"
SEDG_VERSION = "1.0.0"

# Build stamp written by the GitHub build (write_build_info.py); absent when running from source
try:
    from build_info import BUILD_COMMIT, BUILD_DATE
except ImportError:
    BUILD_COMMIT, BUILD_DATE = "", ""

# Where the helper looks for updates (the GitHub release the build publishes)
UPDATE_API = os.environ.get("SEDG_UPDATE_URL",
                            "https://api.github.com/repos/siva-insights/synthstudy.github.io/releases/tags/latest")
RELEASES_PAGE = "https://github.com/siva-insights/synthstudy.github.io/releases/latest"
MAC_ASSET, WINDOWS_ASSET = "OLSEDG-Helper-mac.zip", "OLSEDG-Helper.exe"

# Hidden dir for history and temp CSV; final XLSX always goes to Downloads
_APP_DIR = Path.home() / ".sedg_helper"
_APP_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = _APP_DIR / "outputs"   # temp CSV lives here
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOADS_DIR = Path.home() / "Downloads"
DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = _APP_DIR / "generation_history.json"

# FastAPI app setup + CORS
app = FastAPI(title="OLSEDG Helper")

ALLOWED_ORIGINS = {
    "https://synthstudy.vercel.app",
    "https://synthstudy-git-pilot-siva-research.vercel.app",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(ALLOWED_ORIGINS),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chrome's Private Network Access policy requires this header on CORS preflight
# responses so that HTTPS pages (Vercel) can POST to http://localhost:8000.
# Simple GET requests (e.g. /health) skip the preflight and work without it;
# POST with JSON triggers a preflight that Chrome blocks without this header.
@app.middleware("http")
async def allow_private_network_access(request: Request, call_next):
    response = await call_next(request)
    if request.method == "OPTIONS":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


def origin_allowed(origin):
    # ponytail: Origin is a browser-forbidden header (page JS can't spoof it), so this blocks browser drive-by. Add token auth only if non-browser/local-process threats matter.
    return origin is None or origin in ALLOWED_ORIGINS


def check_origin(request: Request):
    if not origin_allowed(request.headers.get("origin")):
        raise HTTPException(status_code=403, detail="Origin not allowed")

# Job state: in-memory dict keyed by job_id and a thread lock for safe updates
JOBS = {}
JOBS_LOCK = Lock()

# Utility functions: context-window estimation, history persistence, timing averages
def estimate_num_ctx(prompt: str) -> int:
    prompt_words = len(str(prompt).split())
    num_ctx = (prompt_words + 500 + 3061) * 2
    return int(num_ctx)
    
def load_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_history_entry(entry):
    history = load_history()
    history.append(entry)

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def get_average_seconds_per_respondent(model_name):
    history = load_history()
    model_rows = [h for h in history if h.get("model_name") == model_name]

    if not model_rows:
        return None

    values = [h["seconds_taken"] for h in model_rows if h.get("seconds_taken")]
    if not values:
        return None

    return sum(values) / len(values)
    
def update_job(job_id, **kwargs):
    with JOBS_LOCK:
        JOBS[job_id].update(kwargs)


# Data models: Pydantic request/response schemas
class Condition(BaseModel):
    condition_number: int
    condition_name: Optional[str] = None
    stimuli: str


class Question(BaseModel):
    question_number: int
    question_text: str
    scale_points: list[str]
    scale_start: int = 1
    scale_type: str = "discrete"
    max_words: int = 0


class PersonaRecord(BaseModel):
    pid: str
    persona: str


class ImageData(BaseModel):
    base64: str
    mimeType: str


class GenerateRequest(BaseModel):
    study_name: str
    model_provider: Literal["local", "openai", "gemini", "anthropic"] = "local"
    model_name: str
    temperature: float
    sample_count_per_condition: int
    conditions: list[Condition]
    questions: list[Question]
    generic_instruction: Optional[str] = None
    persona_source: Literal["default", "custom", "none"] = "default"
    persona_order: Literal["random", "sequential"] = "random"
    stimuli_assignment: Literal["random", "sequential"] = "random"
    custom_personas: Optional[list[PersonaRecord]] = None
    images: Optional[dict[str, ImageData]] = None
    seed: Optional[int] = None
    think: Optional[Union[bool, str]] = None   # reasoning (thinking) setting for models that support it

class SaveFileRequest(BaseModel):
    filename: str
    content_base64: str


# API endpoints
@app.get("/health")
def health():
    return {"helper_running": True, "message": "OLSEDG Helper is running",
            "build_commit": BUILD_COMMIT, "build_date": BUILD_DATE}

@app.post("/save-file", dependencies=[Depends(check_origin)])
def save_file(req: SaveFileRequest):
    safe_name = Path(req.filename).name  # strip any path traversal
    if Path(safe_name).suffix.lower() not in {".csv", ".xlsx"}:
        raise HTTPException(status_code=400, detail="Only .csv or .xlsx files are allowed")
    content = base64.b64decode(req.content_base64)
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 50MB limit")
    dest = OUTPUT_DIR / safe_name
    with open(dest, "wb") as f:
        f.write(content)
    return {"success": True, "path": str(dest)}

@app.get("/estimate-time/{model_name:path}/{total_respondents}", dependencies=[Depends(check_origin)])
def estimate_time(model_name: str, total_respondents: int):
    avg_seconds = get_average_seconds_per_respondent(model_name)

    if avg_seconds is None:
        return {
            "success": True,
            "has_history": False,
            "message": "No prior timing history available for this model."
        }

    estimated_seconds = avg_seconds * total_respondents
    estimated_minutes = round(estimated_seconds / 60, 1)

    return {
        "success": True,
        "has_history": True,
        "model_name": model_name,
        "average_seconds_per_respondent": round(avg_seconds, 2),
        "total_respondents": total_respondents,
        "estimated_seconds": round(estimated_seconds, 1),
        "estimated_minutes": estimated_minutes,
        "message": f"Estimated generation time: approximately {estimated_minutes} minutes."
    }

def model_name_matches(wanted, installed):
    # Ollama stores a model pulled without a tag (e.g. "llama3.2") as "llama3.2:latest"
    wanted = (wanted or "").strip()
    return installed == wanted or (":" not in wanted and installed == f"{wanted}:latest")


def pull_error_message(model, error):
    if "file does not exist" in error or "not found" in error:
        return (f'"{model}" was not found in the Ollama library. Check the spelling '
                f'(for example gemma3:4b) at ollama.com/library.')
    return f"Ollama could not download {model}: {error}"


THINK_LEVELS = ["low", "medium", "high"]


def ollama_model_info(model_name):
    """What Ollama reports about an installed model: thinking support, exact version and the default
    settings it uses for anything SEDG does not set itself."""
    info = {"installed": False, "name": model_name, "thinking": False, "think_levels": None, "digest": "",
            "family": "", "quantization": "", "parameter_size": "", "default_parameters": "", "ollama_version": ""}
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json().get("models", [])
        match = next((m for m in tags if model_name_matches(model_name, m.get("name", ""))), None)
        if not match:
            return info
        info.update(installed=True, name=match["name"], digest=match.get("digest", ""))
        show = requests.post(f"{OLLAMA_URL}/api/show", json={"model": match["name"]}, timeout=10).json()
        details = show.get("details") or {}
        info.update(
            family=details.get("family", ""),
            quantization=details.get("quantization_level", ""),
            parameter_size=details.get("parameter_size", ""),
            default_parameters="; ".join(" ".join(line.split())
                                         for line in (show.get("parameters") or "").splitlines() if line.strip()),
        )
        info["thinking"] = "thinking" in (show.get("capabilities") or [])
        # Most thinking models only switch thinking on or off; gpt-oss takes a level instead
        if info["thinking"] and details.get("family", "").lower().replace("-", "").replace("_", "") == "gptoss":
            info["think_levels"] = THINK_LEVELS
        info["ollama_version"] = requests.get(f"{OLLAMA_URL}/api/version", timeout=5).json().get("version", "")
    except Exception:
        pass
    return info


def resolve_think(requested, info):
    """(value to send as Ollama's "think", text for the reasoning_effort column). Never sends "think" to a
    model without a thinking mode: Ollama rejects that request."""
    if not info.get("thinking"):
        return None, "not supported by this model"
    if requested is None:
        return None, "not sent (model default)"
    if isinstance(requested, str):
        level = requested.strip().lower()
        if level in ("on", "true"):
            requested = True
        elif level in ("off", "false"):
            requested = False
        elif info.get("think_levels"):
            requested = level
        else:   # a level for a model that only switches thinking on or off: Ollama treats it as on
            return True, f'think: true ("{level}" levels are not available for this model)'
    return requested, f"think: {json.dumps(requested)}"


@app.get("/model-info/{model_name:path}", dependencies=[Depends(check_origin)])
def model_info(model_name: str):
    return {"success": True, **ollama_model_info(model_name)}


HF_MODEL_RE = re.compile(r"^(?:https?://)?(?:hf\.co|huggingface\.co)/([\w.-]+/[\w.-]+?)(?::([\w.-]+))?/?$", re.I)
GGUF_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:UD-)?(?:IQ\d_[A-Z0-9]+(?:_[A-Z0-9]+)?|TQ\d_\d|Q\d_K(?:_[A-Z]{1,2})?|Q\d_\d|BF16|F16|F32|MXFP4))(?![A-Za-z0-9])",
    re.I)
HF_MANIFEST_ACCEPT = {"Accept": "application/vnd.docker.distribution.manifest.v2+json"}


def huggingface_tag_help(model, error):
    """For a failed hf.co/... download: (message, [(name, size_text)]) with the names Hugging Face
    really serves to Ollama, or None when the model isn't from Hugging Face or the tag was fine."""
    match = HF_MODEL_RE.match((model or "").strip())
    if not match:
        return None
    repo, tag = match.group(1), match.group(2) or "latest"
    try:
        tree = requests.get(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1", timeout=10)
    except requests.RequestException:
        return None
    if tree.status_code in (401, 403, 404):
        return (f'Hugging Face could not find "{repo}", or it is private or gated. Check the name '
                f"on huggingface.co/{repo} (it is usually written as hf.co/owner/model-name).", [])
    if not tree.ok:
        return None
    try:   # the typed version exists: the download failed for another reason, so give the usual message
        if requests.get(f"https://huggingface.co/v2/{repo}/manifests/{tag}",
                        headers=HF_MANIFEST_ACCEPT, timeout=10).ok:
            return None
    except requests.RequestException:
        return None
    candidates = []
    for f in tree.json():
        name = f.get("path", "").rsplit("/", 1)[-1]
        if not name.lower().endswith(".gguf") or "mmproj" in name.lower():
            continue
        for quant in GGUF_QUANT_RE.findall(name[:-5]):
            if quant.upper() not in (c.upper() for c in candidates):
                candidates.append(quant)
    working = []
    for candidate in candidates[:15] + ["latest"]:
        if candidate.lower() == tag.lower():
            continue
        try:
            r = requests.get(f"https://huggingface.co/v2/{repo}/manifests/{candidate}",
                             headers=HF_MANIFEST_ACCEPT, timeout=10)
        except requests.RequestException:
            continue
        if not r.ok:
            continue
        size = sum(l.get("size", 0) for l in r.json().get("layers", [])
                   if l.get("mediaType", "").endswith(".model"))
        working.append((f"hf.co/{repo}:{candidate}", f"{size / 1e9:.1f} GB" if size else ""))
    if not working:
        return (f'Ollama cannot download any version of "{repo}" from Hugging Face. The model may only work '
                f"with other software (for example llama.cpp); check its page on huggingface.co/{repo}.", [])
    # Usual choice first: Q4_K_M (Ollama's normal default), then "latest", then the rest
    working.sort(key=lambda w: 0 if w[0].upper().endswith(":Q4_K_M") else 1 if w[0].endswith(":latest") else 2)
    return (f'Hugging Face has no "{tag}" version of this model that Ollama can download. '
            f"Click one of the names below to use it, then click Install Model.", working)


@app.get("/check-model/{model_name:path}", dependencies=[Depends(check_origin)])
def check_model(model_name: str):
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()

        models = response.json().get("models", [])
        installed_models = [m["name"] for m in models]
        model_installed = any(model_name_matches(model_name, n) for n in installed_models)

        return {
            "helper_running": True,
            "ollama_running": True,
            "model": model_name,
            "model_installed": model_installed,
            "ready_to_use": model_installed,
            "installed_models": installed_models,
        }

    except requests.exceptions.RequestException:
        return {
            "helper_running": True,
            "ollama_running": False,
            "model_installed": False,
            "ready_to_use": False,
            "message": "Ollama is not running.",
        }


def _sort_by_pid(df: pd.DataFrame) -> pd.DataFrame:
    # Numeric sort first: string sort on IDs like "1","10","2" gives wrong order ("1","10","2")
    try:
        numeric = pd.to_numeric(df["pid"], errors="raise")
        return df.iloc[numeric.argsort().values].reset_index(drop=True)
    except (ValueError, TypeError):
        return df.sort_values("pid").reset_index(drop=True)


def sample_personas(df_small: pd.DataFrame, total_needed: int, sequential: bool = False, seed=None):
    if sequential:
        # Tile the sorted list enough times so we can slice exactly total_needed rows;
        # cyclic wrap handles the case where more respondents are needed than personas available
        reps = (total_needed // len(df_small)) + 1
        return pd.concat([df_small] * reps, ignore_index=True).iloc[:total_needed].reset_index(drop=True)
    # Random sampling: sample with replacement only when the pool is smaller than what's needed
    replace = total_needed > len(df_small)
    # ponytail: seed makes local-path persona selection reproducible; pd.sample(random_state=int) is deterministic and thread-safe
    return df_small.sample(
        n=total_needed,
        replace=replace,
        random_state=seed if seed is not None else random.randint(1, 999999)
    ).reset_index(drop=True)


def load_personas(
    total_needed: int,
    custom_personas: Optional[list[PersonaRecord]] = None,
    use_personas: bool = True,
    sequential: bool = False,
    seed=None
):
    if not use_personas:
        return pd.DataFrame([
            {"pid": f"no_persona_{i + 1}", "persona_summary": ""}
            for i in range(total_needed)
        ])

    if custom_personas:
        df_small = pd.DataFrame([
            {"pid": p.pid, "persona_summary": p.persona}
            for p in custom_personas
        ]).dropna()

        df_small["persona_summary"] = df_small["persona_summary"].astype(str).str.strip()
        df_small = df_small[df_small["persona_summary"] != ""]

        if df_small.empty:
            raise ValueError("Custom persona file must include at least one non-empty persona.")

        if sequential:
            df_small = _sort_by_pid(df_small)

        return sample_personas(df_small, total_needed, sequential=sequential, seed=seed)

    ds = load_dataset("LLM-Digital-Twin/Twin-2K-500", "full_persona")

    if hasattr(ds, "keys"):
        split_name = list(ds.keys())[0]
        df = ds[split_name].to_pandas()
    else:
        df = ds.to_pandas()

    df_small = df[["pid", "persona_summary"]].dropna().copy()
    if sequential:
        df_small = _sort_by_pid(df_small)
    return sample_personas(df_small, total_needed, sequential=sequential, seed=seed)


def build_prompt(
    persona,
    stimuli,
    questions,
    generic_instruction: Optional[str] = None,
    include_persona: bool = True,
    images: Optional[dict] = None,
):
    # Two default templates: one with persona framing, one without (persona_source="none").
    # A user-supplied generic_instruction replaces both defaults entirely.
    question_lookup = {}

    for q in questions:
        if q.scale_type == "text":
            max_words_str = f"{q.max_words} words" if q.max_words > 0 else "unlimited"
            embedded_question = f"""
[Q{q.question_number}]
Question: {q.question_text}
Response type: Text
Max words: {max_words_str}
Please provide a text response within the allowed word count.
[/Q{q.question_number}]
""".strip()
        else:
            min_code = q.scale_start
            max_code = q.scale_start + len(q.scale_points) - 1

            scale_text = "\n".join(
                [f"{q.scale_start + i} = {label}" for i, label in enumerate(q.scale_points)]
            )

            if q.scale_type == "continuous":
                range_instruction = (
                    f"Allowed response range: {min_code} to {max_code}\n"
                    f"Please select a number in the range."
                )
            else:
                range_instruction = (
                    f"Allowed response codes: {min_code} to {max_code}\n"
                    f"Please select an integer in the range."
                )

            response_type_label = "Continuous" if q.scale_type == "continuous" else "Discrete"
            embedded_question = f"""
[Q{q.question_number}]
Question: {q.question_text}
Response type: {response_type_label}
{range_instruction}
Response scale:
{scale_text}
[/Q{q.question_number}]
""".strip()

        question_lookup[q.question_number] = embedded_question

    embedded_stimuli = stimuli

    for q in questions:
        placeholder = f"{{Q{q.question_number}}}"
        embedded_stimuli = embedded_stimuli.replace(
            placeholder,
            question_lookup[q.question_number]
        )

    # Replace {Imagen} placeholders: label them so the model knows which image is which,
    # then strip any remaining ones for conditions that don't use images.
    if images:
        for idx in images:
            embedded_stimuli = embedded_stimuli.replace(f"{{Image{idx}}}", f"[Image {idx}]")
    embedded_stimuli = re.sub(r"\{Image\d+\}", "", embedded_stimuli)

    answer_template = "\n".join(
        [f'Q{q.question_number}="?"' if q.scale_type == "text" else f"Q{q.question_number}=?"
         for q in questions]
    )

    default_prompt_template = """
You are simulating one synthetic survey respondent.

Your task:
1. Read the respondent persona.
2. Read the study materials exactly as a survey participant would see them.
3. Answer each embedded survey question from this respondent's perspective.
4. Use the respondent persona, the study materials, response scale, and scale type for each question when choosing answers.

Respondent persona:
{persona}

Study materials with embedded questions:
{embedded_stimuli}

Important rules:
* Use only the allowed response codes or response format for each question.
* Match each answer to the question type:
    * Discrete scale: use an integer.
    * Continuous scale: use a number/float.
    * Text response: write text within the allowed word limit.
* Do not use values below the minimum code or above the maximum code.
* Return only the final responses. Do not include explanations, markdown, or repeat questions.
* Return answers only in this format: {answer_template}
""".strip()

    no_persona_prompt_template = """
You are simulating one synthetic survey respondent.

Your task:
1. Read the study materials exactly as a survey participant would see them.
2. Answer each embedded survey question from a participant's perspective.
3. Use the respondent persona, the study materials, response scale, and scale type for each question when choosing answers.

Study materials with embedded questions:
{embedded_stimuli}

Important rules:
* Use only the allowed response codes or response format for each question.
* Match each answer to the question type:
    * Discrete scale: use an integer.
    * Continuous scale: use a number/float.
    * Text response: write text within the allowed word limit.
* Do not use values below the minimum code or above the maximum code.
* Return only the final responses. Do not include explanations, markdown, or repeat questions.
* Return answers only in this format: {answer_template}
""".strip()

    prompt_template = (generic_instruction or "").strip()

    if not prompt_template:
        prompt_template = default_prompt_template if include_persona else no_persona_prompt_template

    if not include_persona:
        prompt_template = re.sub(
            r"\n?Respondent persona:\s*\n\{persona\}\s*\n",
            "\n",
            prompt_template
        )
        prompt_template = re.sub(
            r"\n?\d+\.\s*Read the respondent persona\.\s*\n?",
            "\n",
            prompt_template
        )
        prompt_template = re.sub(r"\n2\. ", "\n1. ", prompt_template)
        prompt_template = re.sub(r"\n3\. ", "\n2. ", prompt_template)
        prompt_template = re.sub(r"\n4\. ", "\n3. ", prompt_template)
        prompt_template = prompt_template.replace("this respondent's perspective", "a participant's perspective")

    prompt = prompt_template.replace("{persona}", str(persona) if include_persona else "")
    prompt = prompt.replace("{embedded_stimuli}", str(embedded_stimuli))
    prompt = prompt.replace("{answer_template}", str(answer_template))

    return prompt


@functools.lru_cache(maxsize=16)   # each image is converted once per run, not once per request
def _to_jpeg_base64(b64_str: str) -> str:
    """Convert any image format to RGB JPEG base64 so Ollama's decoder always accepts it."""
    from PIL import Image
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_ollama(model_name, prompt, temperature, images=None, seed=None, num_ctx=None, think=None, with_thinking=False):
    num_ctx = num_ctx or estimate_num_ctx(prompt)

    options = {
        "temperature": temperature,
        "num_ctx": num_ctx
    }
    if seed is not None:
        options["seed"] = seed

    # Ollama returns a thinking model's reasoning in its own "thinking" field, apart from the answer
    if images:
        body = {
            "model": model_name,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": [_to_jpeg_base64(img.base64) for img in images.values()]
            }],
            "stream": False,
            "options": options
        }
        if think is not None:
            body["think"] = think
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=900)
        if not response.ok:
            raise RuntimeError(
                f"Ollama vision error {response.status_code}: {response.text}"
            )
        message = response.json().get("message", {})
        text, thinking = message.get("content", ""), message.get("thinking") or ""
    else:
        body = {"model": model_name, "prompt": prompt, "stream": False, "options": options}
        if think is not None:
            body["think"] = think
        response = requests.post(f"{OLLAMA_URL}/api/generate", json=body, timeout=900)
        if not response.ok:
            raise RuntimeError(
                f"Ollama /api/generate error {response.status_code}: {response.text}"
            )
        result = response.json()
        text, thinking = result.get("response", ""), result.get("thinking") or ""
    return (text, thinking) if with_thinking else text


def parse_answers(raw_text, questions):
    answers = {}
    invalid_questions = []

    for q in questions:
        q_num = q.question_number

        if q.scale_type == "text":
            match = re.search(rf'Q{q_num}\s*=\s*"([^"]*)"', raw_text, re.IGNORECASE)
            if not match:
                match = re.search(rf"Q{q_num}\s*=\s*(.+)", raw_text, re.IGNORECASE)
            if match:
                answers[f"Q{q_num}"] = match.group(1).strip()
            else:
                answers[f"Q{q_num}"] = ""
                invalid_questions.append(f"Q{q_num}")
        else:
            min_code = q.scale_start
            max_code = q.scale_start + len(q.scale_points) - 1
            is_continuous = q.scale_type == "continuous"

            pattern = rf"Q{q_num}\s*=\s*(-?\d+\.?\d*)"
            match = re.search(pattern, raw_text, re.IGNORECASE)

            if match:
                value = float(match.group(1)) if is_continuous else int(match.group(1))
                answers[f"Q{q_num}"] = value

                if not (min_code <= value <= max_code):
                    invalid_questions.append(f"Q{q_num}")
            else:
                answers[f"Q{q_num}"] = ""
                invalid_questions.append(f"Q{q_num}")

    validation = "valid" if not invalid_questions else "invalid"

    return answers, validation, invalid_questions
    
LARGE_MODEL_BYTES = 6 * 1024**3   # about 8B parameters at 4-bit; bigger models run one request at a time


def ollama_parallel_requests(model_name):
    """How many respondents to send to Ollama at once: 3 for small models, 1 for large ones."""
    try:
        models = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json().get("models", [])
        for m in models:
            if model_name_matches(model_name, m.get("name", "")):
                return 3 if 0 < m.get("size", 0) <= LARGE_MODEL_BYTES else 1
    except Exception:
        pass
    return 1


def ollama_cpu_notice(model_name):
    """A note for the user when part of the loaded model runs on the CPU (often several times slower)."""
    try:
        for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=3).json().get("models", []):
            if not (model_name_matches(model_name, m.get("name", "")) or model_name_matches(model_name, m.get("model", ""))):
                continue
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            if not size or vram >= size * 0.99:
                return None
            if vram == 0:
                return (f"{model_name} is running on the CPU only, which is slow. "
                        f"A smaller model would run faster.")
            cpu_share = round((1 - vram / size) * 100)
            return (f"About {cpu_share}% of {model_name} is running on the CPU because it does not fit in "
                    f"graphics memory, which slows generation. A smaller model would run faster.")
    except Exception:
        pass
    return None


def get_valid_response_with_retries(model_name, prompt, temperature, questions, max_retries=5, images=None, seed=None, num_ctx=None, think=None, with_thinking=False):
    # Retry up to max_retries times; if the response is still invalid after all attempts,
    # save the last attempt as-is so no respondent row is silently dropped from the output.
    last_raw_response = ""
    last_answers = {}
    last_validation = "invalid"
    last_invalid_questions = []
    last_thinking = ""

    def _result(*values, thinking=""):
        return (*values, thinking) if with_thinking else values

    for attempt in range(1, max_retries + 1):
        if with_thinking:
            raw_response, thinking = call_ollama(model_name, prompt, temperature, images=images, seed=seed,
                                                 num_ctx=num_ctx, think=think, with_thinking=True)
        else:
            raw_response, thinking = call_ollama(model_name, prompt, temperature, images=images, seed=seed,
                                                 num_ctx=num_ctx, think=think), ""
        answers, validation, invalid_questions = parse_answers(raw_response, questions)

        if validation == "valid":
            return _result(answers, validation, invalid_questions, attempt, raw_response, thinking=thinking)

        last_raw_response = raw_response
        last_answers = answers
        last_validation = validation
        last_invalid_questions = invalid_questions
        last_thinking = thinking

    return _result(last_answers, last_validation, last_invalid_questions, max_retries, last_raw_response,
                   thinking=last_thinking)

def create_docx(data, filepath):
    doc = Document()

    doc.add_heading("OLSEDG Study Inputs", level=1)

    doc.add_heading("Study Information", level=2)
    doc.add_paragraph(f"Study Name: {data.study_name}")
    doc.add_paragraph(f"Model: {data.model_name}")
    doc.add_paragraph(f"Temperature: {data.temperature}")
    doc.add_paragraph(f"Samples per Condition: {data.sample_count_per_condition}")
    doc.add_paragraph(f"Number of Conditions: {len(data.conditions)}")

    doc.add_heading("Conditions and Stimuli", level=2)
    for c in data.conditions:
        doc.add_heading(f"Condition {c.condition_number}", level=3)
        doc.add_paragraph(c.stimuli)

    doc.add_heading("Questions and Response Scales", level=2)
    for q in data.questions:
        doc.add_heading(f"Q{q.question_number}: {q.question_text}", level=3)
        for i, label in enumerate(q.scale_points, start=q.scale_start):
            doc.add_paragraph(f"{i} = {label}")

    doc.save(filepath)


def _write_xlsx_with_manifest(csv_path, xlsx_path, manifest):
    # ponytail: manifest is a flat key/value sheet, not a full audit log; extend if per-row provenance diffs are ever needed
    df = pd.read_csv(csv_path)
    manifest_df = pd.DataFrame(list(manifest.items()), columns=["field", "value"])
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Sheet1", index=False)
        manifest_df.to_excel(writer, sheet_name="manifest", index=False)


EXCEL_CELL_LIMIT = 32767


def _excel_cell(text):
    # Excel cells hold at most 32,767 characters; very long thinking is cut with a note rather than breaking the file
    if len(text) <= EXCEL_CELL_LIMIT:
        return text
    note = " … [cut: thinking was longer than an Excel cell can hold]"
    return text[:EXCEL_CELL_LIMIT - len(note)] + note


# Self-update: compare this build with the latest GitHub release, download it, check it against
# GitHub's checksum, then a small script swaps it in after the helper closes and reopens it.
# Anything that can't be done safely falls back to the manual download page.
def check_for_update(build_commit=None):
    """{"status": "up_to_date" | "update_available" | "source" | "unknown", "release": {...}}"""
    build_commit = BUILD_COMMIT if build_commit is None else build_commit
    if not build_commit:
        return {"status": "source"}
    try:
        release = requests.get(UPDATE_API, timeout=10, headers={"Accept": "application/vnd.github+json"}).json()
    except Exception:
        return {"status": "unknown"}
    body = release.get("body") or ""
    commit = re.search(r"commit:\s*([0-9a-f]{40})", body)
    if not commit:
        return {"status": "unknown"}
    built = re.search(r"built:\s*(\d{4}-\d{2}-\d{2})", body)
    info = {"commit": commit.group(1), "date": built.group(1) if built else "",
            "assets": {a.get("name"): a for a in release.get("assets", [])}}
    return {"status": "up_to_date" if commit.group(1) == build_commit else "update_available", "release": info}


def current_install():
    """("mac", path to the .app) or ("windows", path to the .exe), or (None, reason it can't self-update)."""
    if not getattr(sys, "frozen", False):
        return None, "This helper is running from source code, so it can't update itself."
    exe = Path(sys.executable).resolve()
    if sys.platform == "darwin":
        app = next((p for p in exe.parents if p.suffix == ".app"), None)
        if app is None:
            return None, "The helper's app bundle could not be found."
        if "/AppTranslocation/" in str(app):
            return None, ("macOS is running the helper from a temporary copy. Move OLSEDG Helper into your "
                          "Applications folder, open it from there, and click Update again.")
        if not os.access(app.parent, os.W_OK):
            return None, f"The helper has no permission to replace itself in {app.parent}."
        return "mac", app
    if sys.platform.startswith("win"):
        if not os.access(exe.parent, os.W_OK):
            return None, f"The helper has no permission to replace itself in {exe.parent}."
        return "windows", exe
    return None, "Automatic updates are only available on Mac and Windows."


def download_verified(asset, dest, progress=None):
    """Download a release file and check it against GitHub's SHA-256 checksum; a mismatch is deleted."""
    digest = asset.get("digest") or ""
    if not digest.startswith("sha256:"):
        raise RuntimeError("The release has no checksum, so the download can't be verified.")
    sha, done, total = hashlib.sha256(), 0, asset.get("size") or 0
    with requests.get(asset["browser_download_url"], stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in response.iter_content(1 << 20):
                f.write(chunk); sha.update(chunk); done += len(chunk)
                if progress and total:
                    progress(done / total)
    if sha.hexdigest() != digest.split(":", 1)[1]:
        Path(dest).unlink(missing_ok=True)
        raise RuntimeError("The download did not match GitHub's checksum, so it was not installed.")


def prepare_mac_update(app, asset, pid, progress=None, opener="open"):
    """Download and unpack the new .app; returns a script that swaps it in once process `pid` exits."""
    import shlex, tempfile
    work = Path(tempfile.mkdtemp(prefix="sedg_update_"))
    zip_path = work / "update.zip"
    download_verified(asset, zip_path, progress)
    subprocess.run(["ditto", "-x", "-k", str(zip_path), str(work / "new")], check=True)   # keeps permissions and links
    new_app = next((work / "new").glob("*.app"), None)
    if new_app is None or not (new_app / "Contents" / "MacOS").is_dir():
        raise RuntimeError("The downloaded update does not contain the helper app.")
    q = shlex.quote
    script = work / "swap.sh"
    script.write_text(f"""#!/bin/bash
while kill -0 {pid} 2>/dev/null; do sleep 0.5; done
OLD={q(str(app))}; NEW={q(str(new_app))}; BAK="$OLD.old-$$"
if mv "$OLD" "$BAK" && mv "$NEW" "$OLD"; then
  rm -rf "$BAK"
  {opener} "$OLD"
else
  if [ -d "$BAK" ] && [ ! -e "$OLD" ]; then mv "$BAK" "$OLD"; fi
  {opener} "$OLD"
  {opener} {q(RELEASES_PAGE)}
fi
rm -rf {q(str(work))}
""")
    script.chmod(0o755)
    return [str(script)]


def prepare_windows_update(exe, asset, progress=None):
    """Download the new .exe beside the current one; returns a batch file that swaps it in once the
    helper has closed (retrying while Windows still holds the old file) and reopens it."""
    import tempfile
    new_exe = exe.with_name(exe.stem + ".new.exe")
    download_verified(asset, new_exe, progress)
    bat = Path(tempfile.gettempdir()) / f"sedg_update_{os.getpid()}.bat"
    bat.write_text(f"""@echo off
set tries=0
:retry
ping -n 2 127.0.0.1 >nul
move /Y "{new_exe}" "{exe}" >nul 2>&1 && goto ok
set /a tries+=1
if %tries% lss 60 goto retry
del "{new_exe}" >nul 2>&1
start "" "{RELEASES_PAGE}"
start "" "{exe}"
goto end
:ok
start "" "{exe}"
:end
(goto) 2>nul & del "%~f0"
""")
    return ["cmd", "/c", str(bat)]


def launch_detached(command):
    if sys.platform.startswith("win"):
        flags = 0x00000200 | 0x08000000   # new process group, no console window
        subprocess.Popen(command, creationflags=flags, close_fds=True)
    else:
        subprocess.Popen(command, start_new_session=True, close_fds=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# Generation job worker: runs in a background thread, generates one respondent per iteration
def run_generation_job(job_id: str, data: GenerateRequest):
    try:
        total_needed = data.sample_count_per_condition * len(data.conditions)
        seed = data.seed if data.seed is not None else random.randint(0, 2**31 - 1)

        update_job(
            job_id,
            status="loading_personas",
            message="Loading respondent personas...",
            completed=0,
            total=total_needed
        )

        use_personas = data.persona_source != "none"
        custom_personas = data.custom_personas if data.persona_source == "custom" else None
        sequential_personas = getattr(data, "persona_order", "random") == "sequential"
        df_personas = load_personas(total_needed, custom_personas, use_personas, sequential=sequential_personas, seed=seed)

        condition_numbers = []
        for c in data.conditions:
            condition_numbers.extend([c.condition_number] * data.sample_count_per_condition)

        if getattr(data, "stimuli_assignment", "random") == "random":
            random.Random(seed).shuffle(condition_numbers)
        # sequential: already in order (C1 × N, C2 × N, …) — no shuffle needed

        condition_lookup = {c.condition_number: c.stimuli for c in data.conditions}
        condition_name_lookup = {
            c.condition_number: c.condition_name or f"Condition {c.condition_number}"
            for c in data.conditions
        }

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_model_name = data.model_name.replace(":", "-").replace("/", "-")
        num_conditions = len(data.conditions)
        samples_per_condition = data.sample_count_per_condition

        xlsx_filename = f"SEDG_{total_needed}samples_{timestamp}.xlsx"
        csv_path = OUTPUT_DIR / f"_tmp_{timestamp}.csv"   # temp; converted to xlsx at end

        question_columns = [f"Q{q.question_number}" for q in data.questions]
        columns = [
            "respondent_id",
            "study_name",
            "pid",
            "persona_summary",
            "condition_code",
            "condition_name",
            "condition_stimuli",
            "model_name",
            "temperature",
            "validation",
            "invalid_questions",
            "retry_count",
            "seconds_taken",
            "prompt",
            "prompt_words",
            "num_ctx_used",
            "raw_response",
            "reasoning_effort",
            "thinking_used",
            "raw_thinking",
            "data_source",
            "sedg_version",
            "provider",
            "seed",
        ] + question_columns
        pd.DataFrame(columns=columns).to_csv(csv_path, index=False)

        update_job(
            job_id,
            status="generating",
            message=f"Generating synthetic responses. Output is being saved continuously to {csv_path}",
            completed=0,
            total=total_needed,
            percent=0,
        )

        job_start_time = time.time()
        last_prompt = ""

        # What Ollama reports about the model, and the reasoning (thinking) setting that will really be sent
        model_info = ollama_model_info(data.model_name)
        think_sent, reasoning_text = resolve_think(data.think, model_info)
        run_settings = {"num_ctx": None, "parallel": None}

        def _manifest():
            return {
                "data_source": "LLM-synthetic",
                "sedg_version": SEDG_VERSION,
                "provider": "ollama",
                "model": data.model_name,
                "temperature": data.temperature,
                "seed": seed,
                "seed_used_for": "persona and condition assignment only (not sent to the model)",
                "prompt_template_hash": hashlib.md5(last_prompt.encode()).hexdigest()[:12],
                "generated_at_utc": datetime.utcnow().isoformat(),
                # Settings actually used, as Ollama reports them
                "reasoning_effort": reasoning_text,
                "model_digest": model_info.get("digest", ""),
                "model_family": model_info.get("family", ""),
                "model_parameter_size": model_info.get("parameter_size", ""),
                "model_quantization": model_info.get("quantization", ""),
                "model_default_parameters (used for any setting SEDG does not send; temperature is always sent)":
                    model_info.get("default_parameters", ""),
                "ollama_version": model_info.get("ollama_version", ""),
                "num_ctx": run_settings["num_ctx"],
                "respondents_at_once": run_settings["parallel"],
            }

        def _stop_now(done):
            if csv_path.exists():
                _xp = DOWNLOADS_DIR / xlsx_filename
                _write_xlsx_with_manifest(csv_path, _xp, _manifest())
                csv_path.unlink(missing_ok=True)
                update_job(job_id, status="stopped", xlsx_path=str(_xp),
                           message=f"Generation stopped after {done} respondents.")
            else:
                update_job(job_id, status="stopped",
                           message=f"Generation stopped after {done} respondents.")

        # Build every respondent's prompt up front
        respondents = []
        for i in range(total_needed):
            condition_number = condition_numbers[i]
            stimuli = condition_lookup[condition_number]

            # Only the questions actually embedded ({Qn} present) in this condition's
            # stimuli are shown to the model, so only those should be expected back.
            embedded_questions = [
                q for q in data.questions if f"{{Q{q.question_number}}}" in stimuli
            ]

            # Collect only the images referenced in this condition's stimuli
            condition_images = None
            if data.images:
                condition_images = {
                    idx: img for idx, img in data.images.items()
                    if f"{{Image{idx}}}" in stimuli
                }
                if not condition_images:
                    condition_images = None

            persona = df_personas.loc[i, "persona_summary"]
            respondents.append({
                "respondent_id": i + 1,
                "condition_number": condition_number,
                "stimuli": stimuli,
                "questions": embedded_questions,
                "pid": df_personas.loc[i, "pid"],
                "persona": persona,
                "images": condition_images,
                "prompt": build_prompt(
                    persona,
                    stimuli,
                    embedded_questions,
                    data.generic_instruction,
                    include_persona=use_personas,
                    images=condition_images,
                ),
            })

        # Speed: Ollama reloads the whole model whenever the context size changes, so the
        # run uses one size, big enough for its longest prompt (answers are unaffected).
        run_num_ctx = max(estimate_num_ctx(r["prompt"]) for r in respondents)
        # Speed: small models answer several respondents at once; rows are still saved in order.
        parallel = ollama_parallel_requests(data.model_name)
        run_settings.update(num_ctx=run_num_ctx, parallel=parallel)
        # At temperature 0 the model gives the same text every time, so a retry can't fix an
        # invalid answer: keep the first answer and move on.
        max_retries = 1 if float(data.temperature) == 0 else 5

        def _respond(r):
            if JOBS.get(job_id, {}).get("stop_requested"):
                return None
            start_time = time.time()
            result = get_valid_response_with_retries(
                data.model_name,
                r["prompt"],
                data.temperature,
                r["questions"],
                max_retries=max_retries,
                images=r["images"],
                # The run seed only decides persona and condition assignment. It is not sent to the
                # model: one shared seed made respondents with identical prompts (No persona, reused
                # personas) and retries give identical answers.
                seed=None,
                num_ctx=run_num_ctx,
                think=think_sent,
                with_thinking=True,
            )
            return result, round(time.time() - start_time, 3)

        executor = ThreadPoolExecutor(max_workers=parallel)
        try:
            futures = [executor.submit(_respond, r) for r in respondents]
            last_done_time = job_start_time

            for i, (r, future) in enumerate(zip(respondents, futures)):
                if JOBS.get(job_id, {}).get("stop_requested"):
                    _stop_now(i); return
                outcome = future.result()
                if outcome is None:   # stop was requested before this respondent started
                    _stop_now(i); return
                (answers, validation, invalid_questions, retry_count, raw_response, raw_thinking), seconds_taken = outcome

                respondent_id = r["respondent_id"]
                condition_number = r["condition_number"]
                prompt = r["prompt"]
                last_prompt = prompt

                # History feeds the website's time estimate, so it records the time per
                # respondent as experienced (several run at once), not each request's own time.
                now = time.time()
                save_history_entry({
                    "timestamp": datetime.now().isoformat(),
                    "model_name": data.model_name,
                    "seconds_taken": round(now - last_done_time, 3),
                    "respondent_id": respondent_id,
                    "condition": condition_number
                })
                last_done_time = now

                if i == 0:
                    notice = ollama_cpu_notice(data.model_name)
                    if notice:
                        update_job(job_id, speed_notice=notice)

                prompt_words = len(str(prompt).split())

                row = {
                    "respondent_id": respondent_id,
                    "study_name": data.study_name,
                    "pid": r["pid"],
                    "persona_summary": r["persona"],
                    "condition_code": condition_number,
                    "condition_name": condition_name_lookup[condition_number],
                    "condition_stimuli": r["stimuli"],
                    "model_name": data.model_name,
                    "temperature": data.temperature,
                    "validation": validation,
                    "invalid_questions": ",".join(invalid_questions),
                    "retry_count": retry_count,
                    "seconds_taken": seconds_taken,
                    "prompt": prompt,
                    "prompt_words": prompt_words,
                    "num_ctx_used": run_num_ctx,
                    "raw_response": str(raw_response).replace("\n", " | "),
                    "reasoning_effort": reasoning_text,
                    # Evidence from the model's own reply: did it actually return any thinking?
                    "thinking_used": "yes" if raw_thinking.strip() else "no",
                    "raw_thinking": _excel_cell(raw_thinking.replace("\n", " | ")),
                    "data_source": "LLM-synthetic",
                    "sedg_version": SEDG_VERSION,
                    "provider": "ollama",
                    "seed": seed,
                }

                # Safety check: if answers accidentally comes as a tuple, take only the answers dictionary
                if isinstance(answers, tuple):
                    answers = answers[0]

                # Safety check: if answers is still not a dictionary, stop with a clear error
                if not isinstance(answers, dict):
                    raise ValueError(f"answers should be a dictionary, but got {type(answers)}: {answers}")

                # Add each question answer manually instead of using row.update()
                for q in data.questions:
                    q_col = f"Q{q.question_number}"
                    row[q_col] = answers.get(q_col, "")
                pd.DataFrame([row]).to_csv(
                    csv_path,
                    mode="a",
                    header=False,
                    index=False
                )

                completed = i + 1
                pending = total_needed - completed
                percent = round((completed / total_needed) * 100, 1)

                elapsed_seconds = time.time() - job_start_time
                avg_seconds_current_run = elapsed_seconds / completed
                estimated_remaining_seconds = avg_seconds_current_run * pending
                estimated_total_seconds = elapsed_seconds + estimated_remaining_seconds

                update_job(
                    job_id,
                    completed=completed,
                    total=total_needed,
                    pending=pending,
                    percent=percent,
                    elapsed_seconds=round(elapsed_seconds, 1),
                    average_seconds_per_respondent=round(avg_seconds_current_run, 2),
                    estimated_remaining_seconds=round(estimated_remaining_seconds, 1),
                    estimated_total_seconds=round(estimated_total_seconds, 1),
                    message=f"{completed}/{total_needed} respondents completed. {pending} remaining."
                )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        # Convert the temp CSV to XLSX (+ manifest sheet) then remove the CSV
        xlsx_path = DOWNLOADS_DIR / xlsx_filename
        _write_xlsx_with_manifest(csv_path, xlsx_path, _manifest())
        csv_path.unlink(missing_ok=True)

        update_job(
            job_id,
            status="complete",
            message="Generation complete",
            completed=total_needed,
            total=total_needed,
            pending=0,
            percent=100,
            estimated_remaining_seconds=0,
            xlsx_path=str(xlsx_path),
        )

    except Exception as e:
        update_job(
            job_id,
            status="error",
            message=str(e)
        )
        

@app.get("/preview-personas/{sample_count}", dependencies=[Depends(check_origin)])
def preview_personas(sample_count: int):
    if sample_count < 1:
        sample_count = 1

    df_personas = load_personas(sample_count, use_personas=True)

    return {
        "success": True,
        "personas": [
            {
                "pid": str(row["pid"]),
                "persona": str(row["persona_summary"])
            }
            for _, row in df_personas.iterrows()
        ]
    }

@app.post("/generate", dependencies=[Depends(check_origin)])
def generate(data: GenerateRequest):
    total_needed = data.sample_count_per_condition * len(data.conditions)
    if total_needed > 5000:
        raise HTTPException(
            status_code=400,
            detail=f"Requested {total_needed} responses exceeds the 5000 per-run limit. Reduce sample count or conditions."
        )
    job_id = str(uuid.uuid4())

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "started",
        "message": "Generation started",
        "completed": 0,
        "total": total_needed,
    }

    thread = Thread(target=run_generation_job, args=(job_id, data), daemon=True)
    thread.start()

    return {
        "success": True,
        "job_id": job_id,
        "total_responses": total_needed
    }


@app.get("/progress/{job_id}", dependencies=[Depends(check_origin)])
def get_progress(job_id: str):
    if job_id not in JOBS:
        return {
            "success": False,
            "message": "Job not found"
        }

    return {
        "success": True,
        **JOBS[job_id]
    }

@app.post("/stop/{job_id}", dependencies=[Depends(check_origin)])
def stop_job(job_id: str):
    if job_id not in JOBS:
        return {"success": False, "message": "Job not found"}
    with JOBS_LOCK:
        JOBS[job_id]["stop_requested"] = True
    return {"success": True}

@app.get("/download-result/{job_id}", dependencies=[Depends(check_origin)])
def download_result(job_id: str):
    from fastapi.responses import FileResponse
    xlsx_path = JOBS.get(job_id, {}).get("xlsx_path")
    if not xlsx_path or not Path(xlsx_path).exists():
        return {"success": False, "message": "File not ready"}
    return FileResponse(
        path=xlsx_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=Path(xlsx_path).name
    )

# tkinter GUI entry point
if __name__ == "__main__":
    import tkinter as tk
    from tkinter import ttk, messagebox
    import webbrowser

    PORT = 8000
    OLLAMA_BASE = "http://localhost:11434"

    # Color palette
    C = {
        "bg":      "#f1f5f9",   # page background
        "card":    "#ffffff",   # card / tab content
        "blue":    "#1e40af",   # primary / header
        "blue2":   "#1d4ed8",   # button hover
        "sky":     "#93c5fd",   # header muted text
        "green":   "#16a34a",   # success
        "green_bg":"#f0fdf4",   # success badge bg
        "red":     "#dc2626",   # error
        "red_bg":  "#fef2f2",   # error badge bg
        "text":    "#1e293b",   # primary text
        "muted":   "#64748b",   # secondary text
        "border":  "#e2e8f0",   # subtle border
        "row":     "#f8fafc",   # alternate row bg
    }

    # Model list / sizes
    MODEL_SIZES = {
        "deepseek-r1:14b": "~9.0 GB", "gemma3:4b": "~3.3 GB",  "gemma3:12b": "~8.1 GB",
        "llama3.1:8b":     "~4.7 GB", "llama3.2:3b": "~2.0 GB", "mistral:7b-instruct": "~4.1 GB",
        "mistral-small3.2:24b": "~14 GB", "qwen2.5:7b": "~4.4 GB",
        "qwen2.5:7b-instruct":  "~4.4 GB", "qwen2.5:14b": "~9.0 GB", "qwen3:14b": "~9.3 GB",
    }
    MODEL_LIST = list(MODEL_SIZES.keys()) + ["Other Model"]

    # Ollama helpers: detect, start, stop, and list installed models
    def _ollama_ok():
        try:
            return requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3).status_code == 200
        except Exception:
            return False

    def _ollama_installed():
        return os.path.exists("/Applications/Ollama.app") or shutil.which("ollama") is not None

    def _start_ollama():
        if os.path.exists("/Applications/Ollama.app"):
            subprocess.Popen(["open", "-a", "Ollama"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            cli = shutil.which("ollama")
            if cli:
                subprocess.Popen([cli, "serve"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _ensure_ollama_running():
        """Start Ollama if needed. Returns True when running."""
        if _ollama_ok():
            return True
        if not _ollama_installed():
            return False
        _start_ollama()
        for _ in range(12):
            time.sleep(1)
            if _ollama_ok():
                return True
        return False

    def _quit_ollama():
        import platform
        if platform.system() == "Darwin":
            # Gracefully quit the macOS app bundle (menu bar icon)
            subprocess.run(["osascript", "-e", 'quit app "Ollama"'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # Force-kill both the app bundle process (Ollama) and the background
            # server process (ollama) — covers both .app and CLI installs
            subprocess.run(["killall", "Ollama"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["killall", "ollama"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif platform.system() == "Windows":
            # taskkill covers both the Ollama tray app and the background server process
            subprocess.run(["taskkill", "/F", "/IM", "ollama.exe"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["taskkill", "/F", "/IM", "ollama app.exe"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _installed_models():
        try:
            r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
            return r.json().get("models", []) if r.ok else []
        except Exception:
            return []

    # FastAPI background server thread: starts uvicorn on localhost:8000
    # log_config=None disables uvicorn's formatter setup, which crashes on Windows
    # when running --windowed (no console) because sys.stdout is None
    config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="error", log_config=None)
    server = uvicorn.Server(config)
    Thread(target=server.run, daemon=True).start()

    # Window + header setup: root window, header bar, notebook widget and shared button helpers
    root = tk.Tk()
    root.title("OLSEDG Helper")
    root.geometry("500x460")
    root.resizable(True, True)
    root.configure(bg=C["bg"])

    # Header bar
    hdr = tk.Frame(root, bg=C["blue"], height=46)
    hdr.pack(fill="x"); hdr.pack_propagate(False)
    tk.Label(hdr, text="OLSEDG Helper", bg=C["blue"], fg="white",
             font=("Helvetica", 14, "bold")).pack(side="left", padx=(16, 6))

    def _build_date_text():
        if not BUILD_DATE:
            return "running from source"
        try:
            return "built " + datetime.strptime(BUILD_DATE, "%Y-%m-%d").strftime("%d %b %Y").lstrip("0")
        except ValueError:
            return "built " + BUILD_DATE
    tk.Label(hdr, text=_build_date_text(), bg=C["blue"], fg=C["sky"],
             font=("Helvetica", 9)).pack(side="left", pady=(4, 0))

    # Update control (top right): checks GitHub, then offers a one-click update
    upd_lbl = tk.Label(hdr, text="Checking for updates…", bg=C["blue"], fg=C["sky"],
                       font=("Helvetica", 9), cursor="hand2")
    upd_lbl.pack(side="right", padx=14)
    _update_state = {"status": None, "release": None, "busy": False}

    def _show_update_state(result):
        _update_state.update(status=result["status"], release=result.get("release"))
        text, colour = {
            "up_to_date": ("✓ Up to date", "#bbf7d0"),
            "update_available": ("⬆ Update available — click to update", "#fde68a"),
            "source": ("Running from source", C["sky"]),
            "unknown": ("Couldn't check for updates (click to retry)", C["sky"]),
        }[result["status"]]
        upd_lbl.config(text=text, fg=colour)

    def check_updates_async():
        upd_lbl.config(text="Checking for updates…", fg=C["sky"])
        def run():
            result = check_for_update()
            root.after(0, lambda: _show_update_state(result))
        Thread(target=run, daemon=True).start()

    def _manual_update(reason):
        _update_state["busy"] = False
        _show_update_state({"status": "update_available", "release": _update_state["release"]})
        if messagebox.askyesno("Update could not be installed",
                               f"{reason}\n\nOpen the download page to update manually instead?"):
            webbrowser.open(RELEASES_PAGE)

    def _exit_for_update():
        # Leave Ollama running: the reopened helper uses it straight away
        server.should_exit = True
        root.destroy()
        os._exit(0)

    def start_update():
        if any(j.get("status") in ("started", "generating") for j in JOBS.values()):
            messagebox.showinfo("Generation running",
                                "A generation is still running. Update the helper after it finishes.")
            return
        kind, target = current_install()
        if kind is None:
            _manual_update(target); return
        asset = (_update_state["release"] or {}).get("assets", {}).get(MAC_ASSET if kind == "mac" else WINDOWS_ASSET)
        if not asset:
            _manual_update("The new version's file was not found in the release."); return
        size_mb = (asset.get("size") or 0) / 1024**2
        if not messagebox.askyesno("Update OLSEDG Helper",
                                   f"Download and install the new version now (about {size_mb:.0f} MB)?\n\n"
                                   "The helper will close and reopen by itself when it is done."):
            return
        _update_state["busy"] = True
        def progress(fraction):
            root.after(0, lambda: upd_lbl.config(text=f"Downloading update… {fraction * 100:.0f}%", fg="#fde68a"))
        def run():
            try:
                if kind == "mac":
                    command = prepare_mac_update(target, asset, os.getpid(), progress)
                else:
                    command = prepare_windows_update(target, asset, progress)
                root.after(0, lambda: upd_lbl.config(text="Installing… the helper will reopen", fg="#fde68a"))
                launch_detached(command)
                root.after(800, _exit_for_update)
            except Exception as ex:
                reason = f"The update failed: {ex}"   # keep the text: Python clears `ex` after this block
                root.after(0, lambda: _manual_update(reason))
        Thread(target=run, daemon=True).start()

    def on_update_click(e=None):
        if _update_state["busy"]:
            return
        if _update_state["status"] == "update_available":
            start_update()
        elif _update_state["status"] in ("up_to_date", "unknown"):
            check_updates_async()
    upd_lbl.bind("<Button-1>", on_update_click)

    # Notebook styles
    sty = ttk.Style(); sty.theme_use("clam")
    sty.configure("TNotebook", background=C["bg"], borderwidth=0, tabmargins=0)
    sty.configure("TNotebook.Tab", padding=[16, 6], font=("Helvetica", 10),
                  background=C["border"], foreground=C["muted"])
    sty.map("TNotebook.Tab",
            background=[("selected", C["card"])],
            foreground=[("selected", C["blue"])])
    sty.configure("TFrame", background=C["card"])
    sty.configure("Horizontal.TProgressbar",
                  troughcolor=C["border"], background=C["blue"],
                  borderwidth=0, thickness=8)

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=10, pady=(6, 10))

    def _btn(parent, text, cmd, **kw):
        """Flat blue button matching SEDG style."""
        b = tk.Button(parent, text=text, command=cmd,
                      bg=C["blue"], fg="white", activebackground=C["blue2"],
                      activeforeground="white", relief="flat", bd=0,
                      padx=14, pady=7, font=("Helvetica", 10, "bold"),
                      cursor="hand2", **kw)
        return b

    def _ghost_btn(parent, text, cmd):
        """Muted secondary button."""
        return tk.Button(parent, text=text, command=cmd,
                         bg=C["border"], fg=C["text"], activebackground="#cbd5e1",
                         relief="flat", bd=0, padx=10, pady=5,
                         font=("Helvetica", 9), cursor="hand2")

    def _card(parent):
        """White card frame with a subtle border feel."""
        return tk.Frame(parent, bg=C["card"], padx=20, pady=18)

    # Tab 1 (Ollama Setup): validate Ollama installation and auto-start if needed
    tab1 = ttk.Frame(nb); nb.add(tab1, text="1. Ollama Setup")
    p1 = _card(tab1); p1.pack(fill="both", expand=True)

    # Title + tooltip
    th = tk.Frame(p1, bg=C["card"]); th.pack(anchor="w")
    tk.Label(th, text="Validate Ollama Setup", font=("Helvetica", 13, "bold"),
             bg=C["card"], fg=C["text"]).pack(side="left")
    tip = tk.Label(th, text="  ⓘ", font=("Helvetica", 11), fg=C["muted"],
                   bg=C["card"], cursor="hand2")
    tip.pack(side="left")

    _tw = [None]
    def _show_tip(e):
        if _tw[0]: return
        w = tk.Toplevel(root); w.overrideredirect(True)
        w.configure(bg=C["text"])
        tk.Label(w, text=("Ollama runs open-source LLMs locally on your computer.\n"
                           "OLSEDG Helper sends prompts to it to generate synthetic\n"
                           "responses — no data ever leaves your machine."),
                 bg=C["text"], fg="white", font=("Helvetica", 10),
                 padx=12, pady=10, justify="left").pack()
        w.geometry(f"+{e.x_root+8}+{e.y_root+8}"); _tw[0] = w
    def _hide_tip(e):
        if _tw[0]: _tw[0].destroy(); _tw[0] = None
    tip.bind("<Enter>", _show_tip); tip.bind("<Leave>", _hide_tip)

    tk.Frame(p1, bg=C["border"], height=1).pack(fill="x", pady=(10, 14))

    t1_stat = tk.Label(p1, text="", font=("Helvetica", 12), bg=C["card"])
    t1_stat.pack(anchor="w")
    t1_det  = tk.Label(p1, text="", font=("Helvetica", 10), fg=C["muted"],
                        bg=C["card"], wraplength=440)
    t1_det.pack(anchor="w", pady=(4, 0))
    t1_lnk  = tk.Label(p1, text="", font=("Helvetica", 10, "underline"),
                        fg=C["blue"], bg=C["card"], cursor="hand2")
    t1_lnk.pack(anchor="w", pady=(4, 0))
    t1_lnk.bind("<Button-1>", lambda e: webbrowser.open("https://ollama.ai"))

    tk.Frame(p1, bg=C["card"], height=6).pack()
    t1_btn = tk.Button(p1, text="Check Again",
                       command=lambda: Thread(target=do_check, daemon=True).start(),
                       bg=C["red_bg"], fg=C["red"], activebackground="#fecaca",
                       relief="flat", bd=0, padx=14, pady=7,
                       font=("Helvetica", 10, "bold"), cursor="hand2")
    t1_btn.pack(anchor="w")

    def do_check():
        root.after(0, lambda: (t1_stat.config(text="Checking…", fg=C["muted"]),
                               t1_det.config(text=""), t1_lnk.config(text="")))
        ok = _ollama_ok()
        if not ok and _ollama_installed():
            root.after(0, lambda: t1_stat.config(text="Ollama found — starting…", fg=C["muted"]))
            _start_ollama()
            for _ in range(12):
                time.sleep(1)
                if _ollama_ok(): ok = True; break
        def u():
            if ok:
                refresh_t3()   # Ollama may have just started: list its models now
                t1_stat.config(text="✓  Ollama is running.", fg=C["green"])
                t1_det.config(text="Proceed to Install Model to choose your LLM.")
                t1_lnk.config(text="")
            elif _ollama_installed():
                t1_stat.config(text="✗  Could not start Ollama.", fg=C["red"])
                t1_det.config(text="Try opening Ollama manually, then click Check Again.")
                t1_lnk.config(text="")
            else:
                t1_stat.config(text="✗  Ollama not installed.", fg=C["red"])
                t1_det.config(text="Download and install Ollama, then click Check Again.")
                t1_lnk.config(text="↗  ollama.ai — download Ollama")
        root.after(0, u)

    # Tab 2 (Install Model): model picker, download progress bar, and ollama pull integration
    tab2 = ttk.Frame(nb); nb.add(tab2, text="2. Install Model")
    p2 = _card(tab2); p2.pack(fill="both", expand=True)

    tk.Label(p2, text="Install a Model", font=("Helvetica", 13, "bold"),
             bg=C["card"], fg=C["text"]).pack(anchor="w")
    tk.Label(p2, text="Choose a model for generating synthetic survey responses.",
             font=("Helvetica", 10), fg=C["muted"], bg=C["card"]).pack(anchor="w", pady=(2, 0))
    tk.Frame(p2, bg=C["border"], height=1).pack(fill="x", pady=(10, 12))

    t2_var = tk.StringVar(value="Select a model")
    t2_cb  = ttk.Combobox(p2, textvariable=t2_var, values=MODEL_LIST,
                           state="readonly", width=32, font=("Helvetica", 11))
    t2_cb.pack(anchor="w")

    # "Other" entry (shown only when Other is selected)
    t2_of = tk.Frame(p2, bg=C["card"])
    t2_ov = tk.StringVar()
    tk.Entry(t2_of, textvariable=t2_ov, font=("Helvetica", 11), width=34,
             bg=C["row"], fg=C["text"], insertbackground=C["text"],
             relief="flat", bd=1).pack(anchor="w", pady=(6, 0))
    tk.Label(t2_of, text="Enter model name (e.g. llama3.2:1b from ollama.com/library)",
             font=("Helvetica", 9), fg=C["muted"], bg=C["card"]).pack(anchor="w", pady=(3, 0))

    # Info badge (size + installed status)
    t2_badge = tk.Frame(p2, bg=C["card"]); t2_badge.pack(anchor="w", pady=(10, 0))
    t2_badge_lbl = tk.Label(t2_badge, text="", font=("Helvetica", 10), bg=C["card"])
    t2_badge_lbl.pack(anchor="w")

    # Progress frame
    t2_pf = tk.Frame(p2, bg=C["card"])
    t2_pg = ttk.Progressbar(t2_pf, style="Horizontal.TProgressbar",
                             mode="determinate", length=440)
    t2_pg.pack(anchor="w")
    t2_pl = tk.Label(t2_pf, text="", font=("Helvetica", 9), fg=C["muted"], bg=C["card"])
    t2_pl.pack(anchor="w", pady=(3, 0))

    t2_stat = tk.Label(p2, text="", font=("Helvetica", 10), bg=C["card"], wraplength=440)
    t2_stat.pack(anchor="w", pady=(6, 0))
    t2_sug = tk.Frame(p2, bg=C["card"])   # names that work, offered after a failed Hugging Face download
    t2_sug.pack(anchor="w")

    def _use_suggested(name):
        t2_var.set("Other Model")
        t2_of.pack(anchor="w", pady=(6, 0), before=t2_badge)
        t2_ov.set(name)
        for w in t2_sug.winfo_children(): w.destroy()
        t2_stat.config(text=f"{name} filled in. Click Install Model.", fg=C["muted"])

    def _show_suggestions(suggestions):
        for w in t2_sug.winfo_children(): w.destroy()
        suggestions = suggestions or []
        for name, size in suggestions[:6]:
            tk.Button(t2_sug, text=f"{name}" + (f"   ({size})" if size else ""),
                      command=lambda n=name: _use_suggested(n),
                      font=("Helvetica", 9), relief="flat", bd=0, bg=C["row"], fg=C["blue"],
                      activebackground=C["border"], padx=8, pady=3, cursor="hand2").pack(anchor="w", pady=2)
        if len(suggestions) > 6:
            tk.Label(t2_sug, text=f"…and {len(suggestions) - 6} more versions on the model's Hugging Face page.",
                     font=("Helvetica", 9), fg=C["muted"], bg=C["card"]).pack(anchor="w")
    t2_lnk  = tk.Label(p2, text="", font=("Helvetica", 10, "underline"),
                        fg=C["blue"], bg=C["card"], cursor="hand2")
    t2_lnk.pack(anchor="w")
    t2_lnk.bind("<Button-1>", lambda e: webbrowser.open("https://synthstudy.vercel.app"))

    tk.Frame(p2, bg=C["card"], height=4).pack()
    t2_btn = tk.Button(p2, text="Install Model", command=lambda: None,
                       bg=C["red_bg"], fg=C["red"], activebackground="#fecaca",
                       relief="flat", bd=0, padx=14, pady=7,
                       font=("Helvetica", 10, "bold"), cursor="hand2")
    t2_btn.pack(anchor="w")

    def _check_installed_async(model_name, callback):
        def run():
            names = [m.get("name", "") for m in _installed_models()]
            callback(any(model_name_matches(model_name, n) for n in names))
        Thread(target=run, daemon=True).start()

    def on_t2_select(e=None):
        val = t2_var.get()
        t2_pf.pack_forget()
        t2_stat.config(text=""); t2_lnk.config(text="")
        t2_badge_lbl.config(text="", bg=C["card"]); t2_badge.config(bg=C["card"])
        if val == "Other Model":
            t2_of.pack(anchor="w", pady=(6, 0), before=t2_badge)
            return
        t2_of.pack_forget()
        if val in ("Select a model", ""):
            return
        sz = MODEL_SIZES.get(val, "")
        t2_badge_lbl.config(text=f"Download size: {sz}" if sz else "Size: checking…",
                             fg=C["muted"], bg=C["card"]); t2_badge.config(bg=C["card"])
        def on_installed(already):
            def u():
                if already:
                    t2_badge.config(bg=C["green_bg"])
                    t2_badge_lbl.config(
                        text=f"✓  Already installed" + (f"  ·  {sz}" if sz else ""),
                        fg=C["green"], bg=C["green_bg"])
                    t2_stat.config(
                        text=f"{val} is ready. You can now generate synthetic responses on SEDG.",
                        fg=C["green"])
                    t2_lnk.config(text="↗  Open SEDG at synthstudy.vercel.app")
                    t2_btn.config(text="Reinstall")
                else:
                    t2_badge.config(bg=C["card"])
                    t2_badge_lbl.config(
                        text=f"Download size: {sz}" if sz else "",
                        fg=C["muted"], bg=C["card"])
                    t2_stat.config(text="")
                    t2_lnk.config(text="")
                    t2_btn.config(text="Install Model")
            root.after(0, u)
        _check_installed_async(val, on_installed)

    t2_cb.bind("<<ComboboxSelected>>", on_t2_select)

    def do_install():
        val   = t2_var.get()
        model = (t2_ov.get().strip() if val == "Other Model"
                 else (None if val in ("Select a model", "") else val))
        if not model:
            t2_stat.config(text="Please select or enter a model name.", fg=C["red"]); return

        t2_btn.config(state="disabled", text="Installing…")
        for w in t2_sug.winfo_children(): w.destroy()
        t2_stat.config(text="", fg=C["muted"])
        t2_pf.pack(anchor="w", pady=(10, 0), before=t2_stat)
        t2_pg["value"] = 0; t2_pl.config(text=""); t2_lnk.config(text="")

        def on_p(status, total, completed):
            def u():
                if total and completed:
                    t2_pg["value"] = int(completed / total * 100)
                    t2_pl.config(text=f"{status}  ·  "
                                      f"{completed/1024**2:.0f} / {total/1024**2:.0f} MB")
                else:
                    t2_pl.config(text=status)
            root.after(0, u)

        def on_done():
            def u():
                t2_pg["value"] = 100; t2_pl.config(text="")
                t2_stat.config(text=f"✓  {model} is ready to use.", fg=C["green"])
                t2_lnk.config(text="↗  Open SEDG at synthstudy.vercel.app")
                t2_btn.config(state="normal", text="Install Model")
                t2_badge.config(bg=C["green_bg"])
                t2_badge_lbl.config(text="✓  Installed", fg=C["green"], bg=C["green_bg"])
                refresh_t3()   # show the new model in Manage Models
            root.after(0, u)

        def on_err(msg, suggestions=None):
            def u():
                t2_stat.config(text=f"Error: {msg}", fg=C["red"])
                _show_suggestions(suggestions)
                t2_pf.pack_forget()
                t2_btn.config(state="normal", text="Install Model")
            root.after(0, u)

        def run():
            # Ensure Ollama is running before pulling
            root.after(0, lambda: t2_pl.config(text="Checking Ollama…"))
            if not _ensure_ollama_running():
                on_err("Ollama is not running. Validate setup in tab 1 first."); return
            root.after(0, lambda: t2_pl.config(text="Connecting to Ollama…"))
            try:
                resp = requests.post(f"{OLLAMA_BASE}/api/pull",
                                     json={"name": model}, stream=True, timeout=None)
                for line in resp.iter_lines():
                    if line:
                        d = json.loads(line)
                        # Ollama reports a failed download (e.g. a misspelled name) as an
                        # "error" line inside an HTTP 200 reply, so check every line
                        if d.get("error"):
                            root.after(0, lambda: t2_pl.config(text="Checking which versions are available…"))
                            hf_help = huggingface_tag_help(model, d["error"])
                            if hf_help:
                                on_err(*hf_help)
                            else:
                                on_err(pull_error_message(model, d["error"]))
                            return
                        on_p(d.get("status", ""), d.get("total", 0), d.get("completed", 0))
                        if d.get("status") == "success":
                            on_done(); return
                if not resp.ok:
                    on_err(f"Ollama could not download {model} (HTTP {resp.status_code})."); return
                on_err("The download stopped before it finished. Check your internet "
                       "connection and click Install Model again.")
            except Exception as ex:
                on_err(str(ex))

        Thread(target=run, daemon=True).start()

    t2_btn.config(command=do_install)

    # Tab 3 (Manage Models): scrollable list of installed models with per-model uninstall
    tab3 = ttk.Frame(nb); nb.add(tab3, text="3. Manage Models")
    p3 = _card(tab3); p3.pack(fill="both", expand=True)

    t3h = tk.Frame(p3, bg=C["card"]); t3h.pack(fill="x")
    tk.Label(t3h, text="Installed Models", font=("Helvetica", 13, "bold"),
             bg=C["card"], fg=C["text"]).pack(side="left")
    t3_ref = _ghost_btn(t3h, "↻  Refresh", lambda: refresh_t3())
    t3_ref.pack(side="right")

    tk.Frame(p3, bg=C["border"], height=1).pack(fill="x", pady=(10, 10))

    # Scrollable model list
    t3_canvas_frame = tk.Frame(p3, bg=C["card"])
    t3_canvas_frame.pack(fill="both", expand=True)
    t3_canvas = tk.Canvas(t3_canvas_frame, bg=C["card"], highlightthickness=0)
    t3_vsb = ttk.Scrollbar(t3_canvas_frame, orient="vertical", command=t3_canvas.yview)
    t3_canvas.configure(yscrollcommand=t3_vsb.set)
    t3_vsb.pack(side="right", fill="y")
    t3_canvas.pack(side="left", fill="both", expand=True)
    t3_list = tk.Frame(t3_canvas, bg=C["card"])
    t3_list_id = t3_canvas.create_window((0, 0), window=t3_list, anchor="nw")

    def _t3_on_resize(e):
        t3_canvas.itemconfig(t3_list_id, width=e.width)
    t3_canvas.bind("<Configure>", _t3_on_resize)

    def _t3_on_frame_resize(e):
        t3_canvas.configure(scrollregion=t3_canvas.bbox("all"))
    t3_list.bind("<Configure>", _t3_on_frame_resize)

    # Mouse wheel scroll
    def _t3_scroll(e):
        t3_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
    t3_canvas.bind_all("<MouseWheel>", _t3_scroll)

    t3_stat = tk.Label(p3, text="", font=("Helvetica", 10), bg=C["card"])
    t3_stat.pack(anchor="w", pady=(6, 0))

    def refresh_t3():
        for w in t3_list.winfo_children(): w.destroy()
        t3_stat.config(text="")
        tk.Label(t3_list, text="Loading…", fg=C["muted"], bg=C["card"],
                 font=("Helvetica", 10)).pack(anchor="w")

        def do():
            models = sorted(_installed_models(), key=lambda m: m.get("name", "").lower())
            def upd():
                for w in t3_list.winfo_children(): w.destroy()
                if not models:
                    tk.Label(t3_list, text="No models installed.", fg=C["muted"],
                             bg=C["card"], font=("Helvetica", 10)).pack(anchor="w")
                    return
                for m in models:
                    name = m.get("name", "")
                    sz   = m.get("size", 0)
                    row  = tk.Frame(t3_list, bg=C["row"], padx=10, pady=7)
                    row.pack(fill="x", pady=3)
                    tk.Label(row, text=name, font=("Helvetica", 10, "bold"),
                             bg=C["row"], fg=C["text"]).pack(side="left")
                    if sz:
                        tk.Label(row, text=f"  {sz/1024**3:.1f} GB",
                                 font=("Helvetica", 9), fg=C["muted"],
                                 bg=C["row"]).pack(side="left")

                    def make_rm(n):
                        def rm():
                            if not messagebox.askyesno(
                                    "Uninstall", f"Remove {n}?\nThis frees up disk space."):
                                return
                            def do_rm():
                                try:
                                    r = requests.delete(f"{OLLAMA_BASE}/api/delete",
                                                        json={"name": n}, timeout=10)
                                    def af():
                                        t3_stat.config(
                                            text=f"✓  {n} removed." if r.ok
                                                 else f"Failed to remove {n}.",
                                            fg=C["green"] if r.ok else C["red"])
                                        refresh_t3()
                                    root.after(0, af)
                                except Exception as ex:
                                    message = str(ex)   # Python clears `ex` after this block
                                    root.after(0, lambda: t3_stat.config(
                                        text=message, fg=C["red"]))
                            Thread(target=do_rm, daemon=True).start()
                        return rm

                    tk.Button(row, text="Uninstall", font=("Helvetica", 9),
                              relief="flat", bd=0, bg=C["red_bg"], fg=C["red"],
                              activebackground="#fecaca", padx=8, pady=3,
                              cursor="hand2", command=make_rm(name)).pack(side="right")
            root.after(0, upd)
        Thread(target=do, daemon=True).start()

    t3_ref.config(command=refresh_t3)
    # Re-read the installed models each time Manage Models is opened
    nb.bind("<<NotebookTabChanged>>",
            lambda e: refresh_t3() if nb.select() == str(tab3) else None)

    # Footer: copyright label at the bottom of the window
    ftr = tk.Frame(root, bg=C["bg"])
    ftr.pack(fill="x", side="bottom")
    tk.Frame(ftr, bg=C["border"], height=1).pack(fill="x")
    tk.Label(ftr,
             text="© 2026 Siva Shanmugam Mariappan and Ashwin Malshe. Licensed under the MIT License.",
             font=("Helvetica", 9), fg=C["muted"], bg=C["bg"]).pack(pady=6)

    # Startup + window close handler: trigger initial Ollama check and wire WM_DELETE_WINDOW
    Thread(target=do_check, daemon=True).start()
    root.after(800, refresh_t3)
    root.after(1500, check_updates_async)

    def on_close():
        try:
            _quit_ollama()
        except Exception:
            pass
        server.should_exit = True
        root.destroy()
        sys.exit(0)

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()
