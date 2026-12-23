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
import http.client
import socket
from urllib.parse import urlsplit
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
from threading import Thread, Lock, Event, local
import uvicorn
import json
import time
import functools
from concurrent.futures import ThreadPoolExecutor, wait as wait_for_futures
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

# The helper uses the first of these ports that is free (some engines, e.g. Splash and vLLM, use 8000 too).
# The website looks for it on the same ports: HELPER_PORTS in index.html.
HELPER_PORTS = (8000, 8017, 8027)
HELPER = {"port": HELPER_PORTS[0]}   # the port in use; the window sets it when it starts the server


def own_origins(port):
    return {f"http://localhost:{port}", f"http://127.0.0.1:{port}"}


ALLOWED_ORIGINS = {"https://synthstudy.vercel.app"} | own_origins(HELPER["port"])

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,   # the set itself, so that a change of port (use_port) counts here too
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


def origin_allowed(origin):
    # ponytail: Origin is a browser-forbidden header (page JS can't spoof it), so this blocks browser drive-by. Add token auth only if non-browser/local-process threats matter.
    return origin is None or origin in ALLOWED_ORIGINS


def check_origin(request: Request):
    if not origin_allowed(request.headers.get("origin")):
        raise HTTPException(status_code=403, detail="Origin not allowed")

def use_port(port):
    """The helper runs on this port: its own pages may call it, those on the other ports may not."""
    ALLOWED_ORIGINS.difference_update(own_origins(HELPER["port"]))
    HELPER["port"] = port
    ALLOWED_ORIGINS.update(own_origins(port))


def _can_open(port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if os.name == "posix":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # as uvicorn does
            probe.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def port_is_free(port):
    """The port can be opened and nothing answers on it. Both matter: a server on [::1] or on all addresses may
    not stop us from opening the port, but would get the browser's requests to localhost."""
    if not _can_open(port):
        return False
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.25)
                if probe.connect_ex((host, port)) == 0:
                    return False
        except OSError:   # no IPv6 on this computer
            pass
    return True


def get_local(url, **options):
    """GET from a server on this computer, never through the proxy that the system may be set to use."""
    with requests.Session() as session:
        session.trust_env = False
        return session.get(url, allow_redirects=False, **options)


def running_helper_port():
    """The port on which another OLSEDG Helper is already running on this computer, or None."""
    for port in HELPER_PORTS:
        if _can_open(port):   # nobody there (asking a closed port takes Windows about two seconds)
            continue
        try:
            reply = get_local(f"http://127.0.0.1:{port}/health", timeout=2).json()
            if isinstance(reply, dict) and reply.get("helper_running"):
                return port
        except Exception:
            pass
    return None


# Job state: in-memory dict keyed by job_id and a thread lock for safe updates
JOBS = {}
JOBS_LOCK = Lock()

# Utility functions: context-window estimation, history persistence, timing averages
def estimate_num_ctx(prompt: str) -> int:
    prompt_words = len(str(prompt).split())
    num_ctx = (prompt_words + 500 + 3061) * 2
    return int(num_ctx)
    
# Context window = room for input + thinking + answer, in tokens. x2 / x4 multiply the longest input of the study;
# the minimum keeps enough room for the answer (x2) and for thinking (x4) when the input is short.
CONTEXT_FACTORS = {"x2": (2, 8000), "x4": (4, 16000)}


def estimate_tokens(prompt, images=0):
    """Rough size in tokens, on the high side, for any language (the exact number is measured by Ollama)."""
    text = str(prompt)
    other = sum(1 for ch in text if ord(ch) > 127)   # e.g. Tamil or Chinese: about a token per character
    return int(max(len(text.split()) * 1.5, (len(text) - other) / 3.5) + other * 1.2 + images * 1500) + 50


def plan_context_window(setting, input_tokens, model_max, thinks):
    """(window in tokens, how it was chosen) for a setting: "x2", "x4", "max", a number, or None (automatic)."""
    if isinstance(setting, str) and setting.strip().isdigit():
        setting = int(setting)
    if isinstance(setting, int) and not isinstance(setting, bool) and setting > 0:
        return (min(setting, model_max) if model_max else setting), f"entered by the user ({setting})"
    if setting == "max" and model_max:
        return model_max, "maximum of the model"
    if setting not in CONTEXT_FACTORS:
        setting = "x4" if thinks or setting == "max" else "x2"
    factor, minimum = CONTEXT_FACTORS[setting]
    window = max(factor * input_tokens, minimum)
    note = f"x{factor} of the longest input" + (f" (minimum {minimum})" if factor * input_tokens < minimum else "")
    if model_max and window > model_max:
        return model_max, note + ", limited to the model's maximum"
    return window, note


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


class LocalServer(BaseModel):
    """Another engine on this computer with an OpenAI-style API (Splash, Atomic Chat, LM Studio, llama.cpp …)."""
    name: str = "Other engine"
    url: str
    api_key: Optional[str] = None   # used for the requests to the engine only; never logged or saved
    details: str = ""               # engine version, quantization … as the user typed it, for the output file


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
    context_window: Optional[Union[int, str]] = None   # "x2", "x4", "max" or a number of tokens; None = automatic
    server: Optional[LocalServer] = None        # None = Ollama
    parallel_requests: Optional[int] = None     # respondents at once (other engines only; Ollama: by model size)

class OpenInstallRequest(BaseModel):
    model: str


class SaveFileRequest(BaseModel):
    filename: str
    content_base64: str


# API endpoints
@app.get("/health")
def health():
    return {"helper_running": True, "message": "OLSEDG Helper is running",
            "other_engines": True,   # the website asks an older helper, which would use Ollama instead, to be updated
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
    info = {"installed": False, "name": model_name, "thinking": False, "think_levels": None, "inputs": [], "max_context": 0, "digest": "",
            "family": "", "quantization": "", "parameter_size": "", "default_parameters": "", "ollama_version": ""}
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json().get("models", [])
        match = next((m for m in tags if model_name_matches(model_name, m.get("name", ""))), None)
        if not match:
            return info
        info.update(installed=True, name=match["name"], digest=match.get("digest", ""),
                    **model_memory_check(match.get("size")))
        show = requests.post(f"{OLLAMA_URL}/api/show", json={"model": match["name"]}, timeout=10).json()
        details = show.get("details") or {}
        info.update(
            family=details.get("family", ""),
            quantization=details.get("quantization_level", ""),
            parameter_size=details.get("parameter_size", ""),
            default_parameters="; ".join(" ".join(line.split())
                                         for line in (show.get("parameters") or "").splitlines() if line.strip()),
        )
        info["max_context"] = next((int(v) for k, v in (show.get("model_info") or {}).items()
                                    if k.endswith(".context_length") and v), 0)
        abilities = show.get("capabilities") or []
        if abilities:
            info["inputs"] = ["text"] + (["image"] if "vision" in abilities else []) \
                                      + (["audio"] if "audio" in abilities else [])
        info["thinking"] = "thinking" in abilities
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


@app.post("/server-models", dependencies=[Depends(check_origin)])
def server_models(server: LocalServer):
    """The models another engine offers, for the website's model menu and Validate Setup."""
    try:
        return {"success": True, "address": server_address(server), "models": list_server_models(server)}
    except (ValueError, RuntimeError) as ex:
        return {"success": False, "message": str(ex)}


# The website's "Install in OLSEDG Helper" button: shows the window at Install Model with the name filled in.
# It never starts a download; the user clicks Install Model. The window sets the handler when it opens.
_OPEN_INSTALL = {"handler": None}


@app.post("/open-install", dependencies=[Depends(check_origin)])
def open_install(req: OpenInstallRequest):
    model = req.model.strip()
    if not re.fullmatch(r"[A-Za-z0-9][\w.:/-]{0,199}", model):
        raise HTTPException(status_code=400, detail="Not a valid model name")
    if _OPEN_INSTALL["handler"] is None:
        return {"success": False, "reason": "no_window"}
    return _OPEN_INSTALL["handler"](model)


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


# Latest Ollama release (GitHub), fetched in the background and cached for 6 hours so no check waits on it
_OLLAMA_LATEST = {"version": "", "checked": 0.0, "busy": False}


def _version_tuple(version):
    return tuple(int(x) for x in re.findall(r"\d+", version or "")[:3])


def _refresh_latest_ollama():
    try:
        tag = requests.get("https://api.github.com/repos/ollama/ollama/releases/latest", timeout=10,
                           headers={"Accept": "application/vnd.github+json"}).json().get("tag_name", "")
        if re.match(r"v?\d+\.\d+", tag or ""):
            _OLLAMA_LATEST["version"] = tag.lstrip("v")
    except Exception:
        pass
    finally:
        _OLLAMA_LATEST["checked"] = time.time()
        _OLLAMA_LATEST["busy"] = False


def ollama_version_status(wait=False):
    """{"installed": "0.31.1", "latest": "0.40.22", "update_available": True} (empty strings when unknown)."""
    if not _OLLAMA_LATEST["busy"] and time.time() - _OLLAMA_LATEST["checked"] > 6 * 3600:
        _OLLAMA_LATEST["busy"] = True
        worker = Thread(target=_refresh_latest_ollama, daemon=True)
        worker.start()
        if wait:
            worker.join(12)
    try:
        installed = requests.get(f"{OLLAMA_URL}/api/version", timeout=3).json().get("version", "")
    except Exception:
        installed = ""
    latest = _OLLAMA_LATEST["version"]
    return {"installed": installed, "latest": latest,
            "update_available": bool(installed and latest and _version_tuple(installed) < _version_tuple(latest))}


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
            **{f"ollama_{k}" if k != "installed" else "ollama_version": v for k, v in ollama_version_status().items()},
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

            # Only labelled points, as in the website's cloud prompt (buildEmbeddedQuestionText in index.html): the
            # range above already gives the ends, and a 0-100 slider would otherwise add 99 empty "37 = " lines
            scale_text = "\n".join(
                [f"{q.scale_start + i} = {label}" for i, label in enumerate(q.scale_points) if label.strip()]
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


def ollama_error_message(model_name, prefix, status_code, text):
    """Ollama's error, with a plain explanation first when the model cannot run in this Ollama at all."""
    raw = f"{prefix} {status_code}: {text}"
    arch = re.search(r"unknown model architecture: '([^']+)'", text)
    if arch:
        return (f"{model_name} can't run in your version of Ollama: its model type ('{arch.group(1)}') is not "
                f"supported. Update Ollama, or choose a model from ollama.com/library. Details: {raw}")
    if re.search(r"failed to read tensor info|error loading model|failed to load model", text):
        return (f"{model_name} can't run in your version of Ollama: Ollama could not load the model file "
                f"(its format is probably newer than this Ollama supports). Update Ollama, or choose a model "
                f"from ollama.com/library. Details: {raw}")
    return raw


class JobStopped(Exception):
    """The run was stopped while this request was waiting for the model."""


class InputTooLong(Exception):
    """The input doesn't fit the context window. The engine refused it instead of cutting it."""
    def __init__(self, tokens=None):
        super().__init__("input too long")
        self.tokens = tokens   # its size, when the engine reports it


# The first two forms give the size of the input: Ollama and llama.cpp; Splash. The rest: Ollama; the OpenAI
# error code (Splash, vLLM); vLLM; LM Studio
TOO_LONG_SIZE_RE = re.compile(r"request \((\d+) tokens\) exceeds|context window: (\d+) tokens >")
TOO_LONG_RE = re.compile(r"exceeds the available context|longer than the context length|input length exceeds the context"
                         r"|context_length_exceeded|exceed_context_size|maximum context length"
                         r"|when context the overflows|greater than the context length", re.I)


def raise_if_input_too_long(text):
    size = TOO_LONG_SIZE_RE.search(text)
    if size or TOO_LONG_RE.search(text):
        raise InputTooLong(int(size.group(1) or size.group(2)) if size else None)


class EngineReply:
    def __init__(self, status_code, text, retry_after=None):
        self.status_code, self.text, self.ok = status_code, text, 200 <= status_code < 300
        self.retry_after = retry_after

    def json(self):
        return json.loads(self.text)


class RunRequests:
    """The requests a run is waiting on. cancel() ends them at once; the engine then stops working on them too."""
    def __init__(self):
        self.lock, self.connections, self.cancelled = Lock(), set(), False

    def cancel(self):
        with self.lock:
            self.cancelled = True
            for connection in self.connections:
                try:
                    if connection.sock:
                        connection.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


_WORKER = local()   # .requests: the RunRequests of the run this worker thread belongs to


def engine_post(engine, base_url, path, body, headers=None):
    """Ask an engine and wait as long as it takes: how long to wait is the user's choice (Stop ends the wait)."""
    run = getattr(_WORKER, "requests", None) or RunRequests()
    url = urlsplit(base_url)
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=10)   # 10 seconds to connect only
    try:
        connection.connect()
        connection.sock.settimeout(None)
        with run.lock:
            if run.cancelled:
                raise JobStopped()
            run.connections.add(connection)
        connection.request("POST", url.path + path, json.dumps(body),
                           {"Content-Type": "application/json", **(headers or {})})
        response = connection.getresponse()
        return EngineReply(response.status, response.read().decode("utf-8", "replace"),
                           response.getheader("Retry-After"))
    except (OSError, http.client.HTTPException) as ex:
        if run.cancelled:
            raise JobStopped() from ex
        raise RuntimeError(f"{engine} stopped responding. It may have been closed or have crashed. Open {engine} and "
                           f"try again. Details: {type(ex).__name__}: {ex}") from ex
    finally:
        with run.lock:
            run.connections.discard(connection)
        connection.close()


def ollama_post(path, body):
    return engine_post("Ollama", OLLAMA_URL, path, body)


def computer_memory_gb():
    """(RAM, NVIDIA graphics memory) in GB; 0 where it can't be read."""
    ram = vram = 0.0
    try:
        if sys.platform.startswith("win"):
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                           [(n, ctypes.c_ulonglong) for n in ("total", "avail", "total_page", "avail_page",
                                                              "total_virtual", "avail_virtual", "avail_extended")]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                ram = status.total / 1024**3
        else:
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except Exception:
        pass
    try:
        if sys.platform != "darwin":
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5,
                                 **({"creationflags": 0x08000000} if sys.platform.startswith("win") else {})).stdout
            vram = sum(float(line) for line in out.split() if line.strip().isdigit()) / 1024
    except Exception:
        pass
    return ram, vram


_COMPUTER_MEMORY = []   # read once: it doesn't change while the helper runs


def model_memory_check(size_bytes):
    """Whether a model of this size fits comfortably: in 3/4 of the RAM (the rest is for the system and
    other apps; a Mac also gives its graphics only about that much) or in the NVIDIA graphics memory."""
    if not _COMPUTER_MEMORY:
        _COMPUTER_MEMORY.append(computer_memory_gb())
    ram, vram = _COMPUTER_MEMORY[0]
    size = (size_bytes or 0) / 1024**3
    return {"size_gb": round((size_bytes or 0) / 1e9, 1), "memory_gb": round(ram),
            "fits_memory": size <= max(ram * 0.75, vram) if size and ram else None}


def _start_reply():
    """Clear what the last reply reported (read by the run after each request on this worker thread)."""
    _WORKER.input_tokens = None      # how many input tokens the model read
    _WORKER.thinking_tokens = 0      # how many tokens it spent on thinking (other engines, where reported)
    _WORKER.cut_off = False          # the reply reached the output limit


def call_ollama(model_name, prompt, temperature, images=None, seed=None, num_ctx=None, think=None, with_thinking=False, num_predict=None):
    num_ctx = num_ctx or estimate_num_ctx(prompt)

    options = {
        "temperature": temperature,
        "num_ctx": num_ctx
    }
    if seed is not None:
        options["seed"] = seed
    if num_predict is not None:
        options["num_predict"] = num_predict
    _start_reply()

    # "truncate": False - an input that doesn't fit is refused; by default Ollama drops part of it without saying so.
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
            "truncate": False,
            "options": options
        }
        if think is not None:
            body["think"] = think
        response = ollama_post("/api/chat", body)
        if not response.ok:
            raise_if_input_too_long(response.text)
            raise RuntimeError(ollama_error_message(model_name, "Ollama vision error", response.status_code, response.text))
        result = response.json()
        _WORKER.input_tokens, _WORKER.cut_off = result.get("prompt_eval_count"), result.get("done_reason") == "length"
        message = result.get("message", {})
        text, thinking = message.get("content", ""), message.get("thinking") or ""
    else:
        body = {"model": model_name, "prompt": prompt, "stream": False, "truncate": False, "options": options}
        if think is not None:
            body["think"] = think
        response = ollama_post("/api/generate", body)
        if not response.ok:
            raise_if_input_too_long(response.text)
            raise RuntimeError(ollama_error_message(model_name, "Ollama /api/generate error", response.status_code, response.text))
        result = response.json()
        _WORKER.input_tokens, _WORKER.cut_off = result.get("prompt_eval_count"), result.get("done_reason") == "length"
        text, thinking = result.get("response", ""), result.get("thinking") or ""
    return (text, thinking) if with_thinking else text


# Other engines on this computer. Splash, Atomic Chat, LM Studio, llama.cpp, vLLM and most others share one API,
# the OpenAI-style /v1/models and /v1/chat/completions, so one client serves them all. The model and its context
# window are loaded in the engine itself; the helper checks before a run that the longest input fits.
class ServerRefused(RuntimeError):
    """The engine answered, but not with a reply from the model."""
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


def server_address(server):
    """The base address, e.g. "http://localhost:1234/v1", from what the user typed ("localhost:1234" is enough).
    Only this computer: study materials must not leave it when "Local Machine" is chosen."""
    text = (server.url or "").strip().rstrip("/")
    try:
        parts = urlsplit(text if "://" in text else f"http://{text}")
        host, port = parts.hostname, parts.port
    except ValueError:
        host = port = None
    if not host or not port or parts.scheme != "http":
        raise ValueError(f"Enter the address of {server.name} with its port, for example http://localhost:1234/v1.")
    if host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError(f"{server.name} has to run on this computer: the address starts with http://localhost.")
    if port == HELPER["port"]:
        raise ValueError(f"Port {port} is used by the OLSEDG Helper itself. Start {server.name} on another port, "
                         f"for example {port + 1}, and enter that address here.")
    path = re.sub(r"/(chat/completions|models)$", "", parts.path)
    return f"http://{'[::1]' if host == '::1' else host}:{port}{path or '/v1'}"


def server_headers(server):
    key = (server.api_key or "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def server_error_message(server, status_code, text):
    """What went wrong, with the engine's own words."""
    try:
        error = json.loads(text)
        error = error.get("error", error) if isinstance(error, dict) else error
        text = (error.get("message") or json.dumps(error)) if isinstance(error, dict) else str(error)
    except ValueError:
        pass
    if status_code in (401, 403):
        return f"{server.name} did not accept the request ({status_code}). Check its API key. Details: {text[:600]}"
    return f"{server.name} error {status_code}: {text[:600]}"


def list_server_models(server):
    """[{"id", "context", "inputs", "reasoning", "quantization"}], as far as the engine reports them.
    "context" is the window the model is loaded with (0 = not reported), not what it was trained for."""
    address = server_address(server)
    try:   # no redirects: they could lead away from this computer
        response = get_local(f"{address}/models", headers=server_headers(server), timeout=10)
    except requests.exceptions.RequestException:
        raise RuntimeError(f"{server.name} did not answer at {address}. Open it, load a model, make sure its local "
                           f"server is on, and check the address.") from None
    if not response.ok:
        raise RuntimeError(server_error_message(server, response.status_code, response.text))
    try:
        entries = response.json()["data"]
        found = [entry for entry in entries if isinstance(entry, dict) and entry.get("id")]
    except (ValueError, KeyError, TypeError):
        raise RuntimeError(f"What answered at {address} is not an OpenAI-style server. Check the address: it "
                           f"usually ends with /v1.") from None
    models = []
    for entry in found:
        # Objects in some engines, plain text in others
        meta, architecture = (value if isinstance(value, dict) else {}
                              for value in (entry.get("meta"), entry.get("architecture")))
        reasoning = entry.get("reasoning")
        models.append({
            "id": str(entry["id"]),
            "context": next((int(size) for size in (entry.get("max_model_len"), entry.get("context_length"),
                                                    meta.get("n_ctx")) if isinstance(size, (int, float)) and size > 0), 0),
            "inputs": entry.get("input_modalities") or architecture.get("input_modalities") or [],
            "reasoning": reasoning if isinstance(reasoning, dict) else None,
            "quantization": str(entry.get("quantization") or meta.get("ftype") or ""),
        })
    return models


def find_server_model(server, model_name):
    """The entry of this model. An unknown name stops the run: some engines answer it with whatever model is
    loaded, and the output file would then name the wrong model."""
    models = list_server_models(server)
    found = next((m for m in models if m["id"] == model_name), None)
    if models and not found:
        names = ", ".join(m["id"] for m in models[:10])
        raise RuntimeError(f"{server.name} has no model named {model_name}. It offers: {names}. Choose one of these "
                           f"in LLM Setup, or load the model in {server.name} first.")
    return found or {}


def split_thinking(content, reasoning):
    """(answer, thinking). Engines return the thinking in a field of its own or inside the text, before </think>.
    Taken out, so that a "Q1=3" the model only considered is never read as its answer."""
    if isinstance(content, list):
        content = "".join(part.get("text") or "" for part in content if isinstance(part, dict))
    content, thinking = content or "", reasoning if isinstance(reasoning, str) else ""
    before, closed, after = content.rpartition("</think>")
    if closed:
        content, inside = after, before
    elif content.lstrip().startswith("<think>"):   # it never got to an answer
        content, inside = "", content
    else:
        return content, thinking
    return content.lstrip(), (thinking + inside.replace("<think>", "", 1)).strip()


def server_think_options(think):
    """What to add to a request for a thinking setting: the ways to say it, the most complete one first. Engines
    differ in which they take, so prepare_server uses the first one that this engine doesn't refuse."""
    if think is None:
        return [{}]
    if think is False:
        off = {"enable_thinking": False}
        return [   # a budget of 0 also stops models that think a little even at "none", such as Inkling 2 in Splash
            {"reasoning_effort": "none", "chat_template_kwargs": off, "thinking_token_budget": 0},
            {"reasoning_effort": "none", "chat_template_kwargs": off},
            {"chat_template_kwargs": off},
            {"reasoning_effort": "none"},
        ]
    if think is True:
        return [{"chat_template_kwargs": {"enable_thinking": True}}]
    return [{"reasoning_effort": str(think)}]


def describe_server_think(think, sent):
    """Text for the reasoning_effort column."""
    if think is None:
        return "not sent (model default)"
    setting = {True: "on", False: "off"}.get(think, think)
    fields = ", ".join(f"{k}={json.dumps(v)}" for k, v in sent.items())
    return f"thinking: {setting} (sent as {fields})"


def call_server(server, model_name, prompt, temperature, images=None, think_fields=None, max_tokens=None):
    """One request to another engine. Returns (answer, thinking)."""
    content = prompt
    if images:
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_to_jpeg_base64(img.base64)}"}}
                   for img in images.values()] + [{"type": "text", "text": prompt}]
    body = {"model": model_name, "messages": [{"role": "user", "content": content}], "temperature": temperature,
            "stream": False, **(think_fields or {})}
    if max_tokens:
        body["max_tokens"] = max_tokens
    _start_reply()
    run = getattr(_WORKER, "requests", None)
    for wait in (2, 5, 10, 20, None):
        response = engine_post(server.name, server_address(server), "/chat/completions", body, server_headers(server))
        if response.status_code != 503 or wait is None:
            break
        # Busy, or still loading the model: the engine says how long to wait, else a little longer each time
        ends = time.time() + (min(int(response.retry_after), 60) if (response.retry_after or "").isdigit() else wait)
        while time.time() < ends:
            if run and run.cancelled:
                raise JobStopped()
            time.sleep(0.2)
    if not response.ok:
        raise_if_input_too_long(response.text)
        raise ServerRefused(server_error_message(server, response.status_code, response.text), response.status_code)
    try:
        result = response.json()
        choice = result["choices"][0]
        message = choice.get("message") or {}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):   # e.g. an error inside a 200 reply
        raise_if_input_too_long(response.text)
        raise ServerRefused(server_error_message(server, response.status_code, response.text),
                            response.status_code) from None
    usage = result.get("usage") or {}
    _WORKER.input_tokens = usage.get("prompt_tokens")
    _WORKER.thinking_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    _WORKER.cut_off = choice.get("finish_reason") == "length"
    _WORKER.reply_model = result.get("model") or ""
    return split_thinking(message.get("content"), message.get("reasoning_content") or message.get("reasoning"))


def prepare_server(server, model_name, think, prompt, images=None):
    """Before a run: let the engine read the longest input once. Returns (fields for the thinking setting, input
    tokens or None). Raises InputTooLong if the engine refuses it for its length, RuntimeError if the run can't start."""
    def read(text):
        call_server(server, model_name, text, 0, images=images, think_fields=fields, max_tokens=1)
        return _WORKER.input_tokens

    refused = None
    for fields in server_think_options(think):
        try:
            size = read(prompt)
            break
        except ServerRefused as ex:
            if ex.status_code not in (400, 422, 500, 501):   # wrong key, unknown model …: not about the setting
                raise
            refused = refused or ex
    else:
        if think is not None:
            fields = {}
            try:   # the same input without the setting: if that is refused too, the setting was not the reason
                read(prompt)
            except ServerRefused:
                raise refused from None
            raise RuntimeError(f"{server.name} did not accept the Reasoning (thinking) setting for {model_name}, so the run "
                               f"was not started. Choose Default in LLM Setup, or set thinking in {server.name} itself. "
                               f"Details: {refused}")
        raise refused
    if not isinstance(size, int) or size <= 0:
        return fields, None

    # Some engines drop part of an input that is too long without saying so. Then the whole input counts fewer
    # tokens than its two halves together (less what every request adds, which an almost empty one shows).
    half = len(prompt) // 2
    middle = prompt.find(" ", half, half + 200)
    middle = middle if middle > 0 else half   # languages written without spaces
    if middle > 0:
        try:
            first, second, empty = read(prompt[:middle]), read(prompt[middle:]), read("Hi")
            expected = first + second - empty
        except InputTooLong:
            raise InputTooLong() from None
        if size < expected - max(20, expected // 100):
            raise InputTooLong(expected)
    return fields, size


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
                text_value = match.group(1).rstrip(".")   # "Q1 = 4." ends a sentence: it is 4
                if not is_continuous and re.fullmatch(r"-?\d+\.0+", text_value):
                    text_value = text_value.split(".")[0]   # 4.0 is the whole number 4
                if not is_continuous and not re.fullmatch(r"-?\d+", text_value):
                    # A decimal (e.g. 0.24) on a whole-number scale is not an allowed answer: leave this
                    # question blank and mark it invalid; the raw response keeps what the model wrote
                    answers[f"Q{q_num}"] = ""
                    invalid_questions.append(f"Q{q_num}")
                    continue
                value = float(text_value) if is_continuous else int(text_value)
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


def describe_invalid_answer(raw_text, answers, invalid_questions):
    """Why an answer can't be used, for the retry_reason column (question numbers and values only)."""
    if not str(raw_text).strip():
        return "no text from the model"
    blank = [q for q in invalid_questions if answers.get(q) == ""]
    decimal = [q for q in blank if re.search(rf"{q}\s*=\s*-?\d", raw_text, re.IGNORECASE)]
    missing = [q for q in blank if q not in decimal]
    return ", ".join(([f"{', '.join(missing)} missing"] if missing else [])
                     + [f"{q} not a whole number" for q in decimal]
                     + [f"{q} outside the scale ({answers[q]})" for q in invalid_questions if q not in blank])


def get_valid_response_with_retries(model_name, prompt, temperature, questions, max_retries=5, images=None, seed=None, num_ctx=None, think=None, with_thinking=False, ask=None):
    # ask: sends the prompt to another engine and returns (answer, thinking); None = Ollama
    # Retry up to max_retries times; if the response is still invalid after all attempts,
    # save the last attempt as-is so no respondent row is silently dropped from the output.
    last_raw_response = ""
    last_answers = {}
    last_validation = "invalid"
    last_invalid_questions = []
    last_thinking = ""
    _WORKER.retry_reasons = []   # why each further request was sent

    def _result(*values, thinking=""):
        return (*values, thinking) if with_thinking else values

    for attempt in range(1, max_retries + 1):
        if ask:
            raw_response, thinking = ask(prompt, temperature, images)
        elif with_thinking:
            raw_response, thinking = call_ollama(model_name, prompt, temperature, images=images, seed=seed,
                                                 num_ctx=num_ctx, think=think, with_thinking=True)
        else:
            raw_response, thinking = call_ollama(model_name, prompt, temperature, images=images, seed=seed,
                                                 num_ctx=num_ctx, think=think), ""
        answers, validation, invalid_questions = parse_answers(raw_response, questions)
        unfinished = bool(ask) and _WORKER.cut_off and not thinking
        if unfinished:
            # It may still have been thinking (not every engine marks that), so no answer is read from it
            answers, validation, invalid_questions = {}, "invalid", [f"Q{q.question_number}" for q in questions]

        if validation == "valid":
            return _result(answers, validation, invalid_questions, attempt, raw_response, thinking=thinking)

        last_raw_response = raw_response
        last_answers = answers
        last_validation = validation
        last_invalid_questions = invalid_questions
        last_thinking = thinking
        if attempt < max_retries:
            cut = " (the reply was cut off at the output limit)" if getattr(_WORKER, "cut_off", False) else ""
            why = "no finished answer" if unfinished else describe_invalid_answer(raw_response, answers, invalid_questions)
            _WORKER.retry_reasons.append(f"Try {attempt}: {why}{cut}")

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


# "Variable Descriptions" sheet: what each column of the output means (the question columns explain themselves).
# The website has its own list for cloud runs: VARIABLE_DESCRIPTIONS in index.html.
VARIABLE_DESCRIPTIONS = {
    "respondent_id": "Number of the synthetic respondent. Each row is one respondent in a separate conversation with the model.",
    "study_name": "Study name you entered.",
    "pid": "ID of the persona given to this respondent. no_persona_1, no_persona_2 etc. if no persona was used.",
    "persona_summary": "Persona text given to the model. Empty if no persona was used.",
    "condition_code": "Number of the experimental condition this respondent was assigned to.",
    "condition_name": "Name you gave the condition.",
    "condition_stimuli": "Stimuli text of the condition as you entered it. {Q1}, {Image1} etc. mark where questions and images were placed.",
    "model_name": "Model that wrote the answers.",
    "temperature": "Randomness setting sent to the model (0 = least random).",
    "validation": "valid = every question has a usable answer. invalid = the model answered, but at least one answer is missing or outside the scale. error = no answer; the reason is in raw_response.",
    "invalid_questions": "Questions whose answer is missing or outside the scale. Empty when all are fine.",
    "retry_count": "How many times the model was asked in all. 1 = asked once; 5 = the maximum (always 1 at temperature 0).",
    "retry_reason": "Why the model was asked again, one reason per extra request (for example: Try 1: Q2 missing), or why it was not asked again. Empty if the first answer was fine.",
    "seconds_taken": "Seconds from sending the request to the final answer, including repeated tries.",
    "prompt": "Full text sent to the model for this respondent.",
    "prompt_words": "Number of words in the prompt.",
    "num_ctx_used": "Context window used, in tokens: the space for the input, the thinking and the answer together. Empty if the engine does not report it.",
    "input_status": "Did the model read the whole input? Complete = yes. Cut off = only part of it. Too long = it did not fit and was not sent.",
    "input_tokens": "Input tokens the model read (text and images), as reported by the engine. For one request: the last one if there were several.",
    "raw_response": "The model's reply exactly as received (line breaks are shown as |), or the reason there is none.",
    "reasoning_effort": "Reasoning (thinking) setting sent to the model, or why none was sent.",
    "thinking_used": "yes = the model returned thinking text for this answer, or the engine counted thinking tokens. no = neither.",
    "raw_thinking": "The model's thinking text, kept apart from its answer. Empty if there was none.",
    "data_source": "LLM-synthetic = the answers were written by an AI model, not by people.",
    "sedg_version": "Version of SEDG that made this file.",
    "provider": "Engine that ran the model on this computer, for example ollama, splash or atomic chat.",
    "seed": "Number that decides which persona and condition each respondent gets. Use the same seed to repeat the assignment. It is not sent to the model.",
}


def _write_xlsx_with_manifest(csv_path, xlsx_path, manifest):
    # ponytail: manifest is a flat key/value sheet, not a full audit log; extend if per-row provenance diffs are ever needed
    df = pd.read_csv(csv_path)
    manifest_df = pd.DataFrame(list(manifest.items()), columns=["field", "value"])
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Sheet1", index=False)
        manifest_df.to_excel(writer, sheet_name="manifest", index=False)
        pd.DataFrame([(c, VARIABLE_DESCRIPTIONS[c]) for c in df.columns if c in VARIABLE_DESCRIPTIONS],
                     columns=["variable", "description"]).to_excel(writer, sheet_name="Variable Descriptions", index=False)
        sheet = writer.sheets["Variable Descriptions"]
        sheet.column_dimensions["A"].width, sheet.column_dimensions["B"].width = 20, 150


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


# Swaps the new .exe in after the helper has closed. Paths come in as environment variables, so any
# folder name works. The old .exe is kept until the new one reports that its window opened; if it doesn't
# within about two minutes, the old one is put back and reopened. Steps are logged next to the script.
WINDOWS_SWAP_SCRIPT = r"""@echo off
set SEDG_N=0
echo %DATE% %TIME% update started >> "%SEDG_LOG%"
:wait
ping -n 2 127.0.0.1 >nul
2>nul ( >>"%SEDG_EXE%" call ) && goto swap
set /a SEDG_N+=1
if %SEDG_N% lss 60 goto wait
echo %TIME% the old helper never closed, nothing was changed >> "%SEDG_LOG%"
goto reopen
:swap
del "%SEDG_BAK%" >nul 2>&1
move /Y "%SEDG_EXE%" "%SEDG_BAK%" >nul 2>&1 || goto reopen
echo %TIME% old version backed up >> "%SEDG_LOG%"
move /Y "%SEDG_NEW%" "%SEDG_EXE%" >nul 2>&1 || goto restore
if not exist "%SEDG_EXE%" goto restore
echo %TIME% new version in place, starting it >> "%SEDG_LOG%"
start "" "%SEDG_EXE%"
set SEDG_N=0
:check
ping -n 3 127.0.0.1 >nul
if exist "%SEDG_UPDATE_MARKER%" goto ok
if not exist "%SEDG_EXE%" goto restore
set /a SEDG_N+=1
if %SEDG_N% lss 60 goto check
:restore
echo %TIME% the new version did not start, putting the old one back >> "%SEDG_LOG%"
taskkill /F /IM "%SEDG_NAME%" >nul 2>&1
ping -n 3 127.0.0.1 >nul
move /Y "%SEDG_BAK%" "%SEDG_EXE%" >nul 2>&1
:reopen
set SEDG_UPDATE_MARKER=
set SEDG_UPDATE_FAILED=1
del "%SEDG_NEW%" >nul 2>&1
if exist "%SEDG_EXE%" start "" "%SEDG_EXE%"
if not exist "%SEDG_EXE%" start "" "%SEDG_PAGE%"
goto end
:ok
echo %TIME% new version is running, update finished >> "%SEDG_LOG%"
del "%SEDG_UPDATE_MARKER%" >nul 2>&1
ping -n 3 127.0.0.1 >nul
del "%SEDG_BAK%" >nul 2>&1
:end
(goto) 2>nul & del "%~f0"
"""


def prepare_windows_update(exe, asset, progress=None):
    """Download the new .exe beside the current one; returns (command, environment) for the swap script."""
    import tempfile
    new_exe = exe.with_name(exe.stem + ".new.exe")
    download_verified(asset, new_exe, progress)
    folder = Path(tempfile.gettempdir())
    bat = folder / f"sedg_update_{os.getpid()}.bat"
    marker = folder / f"sedg_update_{os.getpid()}.started"
    marker.unlink(missing_ok=True)
    bat.write_text(WINDOWS_SWAP_SCRIPT, encoding="ascii")
    return ["cmd", "/c", str(bat)], {
        "SEDG_EXE": str(exe), "SEDG_NEW": str(new_exe), "SEDG_BAK": str(exe.with_name(exe.stem + ".old.exe")),
        "SEDG_NAME": exe.name, "SEDG_PAGE": RELEASES_PAGE, "SEDG_LOG": str(folder / "sedg_update.log"),
        "SEDG_UPDATE_MARKER": str(marker),
        # Without this, the new .exe (same path as this one) takes itself for a worker of this process and
        # looks for its files in our temporary folder, which is gone by then: it never opens.
        "PYINSTALLER_RESET_ENVIRONMENT": "1",
    }


def confirm_update_started():
    """Called once the window is open: tells a waiting update script that this version works."""
    marker = os.environ.pop("SEDG_UPDATE_MARKER", "")
    if marker:
        try:
            Path(marker).write_text("started")
        except OSError:
            pass


def launch_detached(command, extra_env=None):
    if sys.platform.startswith("win"):
        flags = 0x00000200 | 0x08000000   # new process group, no console window
        subprocess.Popen(command, creationflags=flags, close_fds=True, env={**os.environ, **(extra_env or {})})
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
            "retry_reason",
            "seconds_taken",
            "prompt",
            "prompt_words",
            "num_ctx_used",
            "input_status",
            "input_tokens",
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

        # What the engine reports about the model, and the reasoning (thinking) setting that will really be sent
        server = data.server   # None = Ollama
        engine = server.name if server else "Ollama"
        if server:
            try:
                model_info = find_server_model(server, data.model_name)
            except RuntimeError:
                csv_path.unlink(missing_ok=True)
                raise
            think_sent, reasoning_text = data.think, ""   # the text follows once the engine has accepted the setting
        else:
            model_info = ollama_model_info(data.model_name)
            think_sent, reasoning_text = resolve_think(data.think, model_info)
        run_settings = {"num_ctx": None, "parallel": None, "window_note": "", "longest_input": None,
                        "max_output": None, "think_fields": {}, "reply_model": ""}

        def _manifest():
            return {
                "data_source": "LLM-synthetic",
                "sedg_version": SEDG_VERSION,
                "provider": engine.lower(),
                "model": data.model_name,
                "temperature": data.temperature,
                "seed": seed,
                "seed_used_for": "persona and condition assignment only (not sent to the model)",
                "prompt_template_hash": hashlib.md5(last_prompt.encode()).hexdigest()[:12],
                "generated_at_utc": datetime.utcnow().isoformat(),
                # Settings actually used, as the engine reports them
                "reasoning_effort": reasoning_text,
                "model_digest": model_info.get("digest", ""),
                "model_family": model_info.get("family", ""),
                "model_parameter_size": model_info.get("parameter_size", ""),
                "model_quantization": model_info.get("quantization", ""),
                "model_default_parameters (used for any setting SEDG does not send; temperature is always sent)":
                    model_info.get("default_parameters", ""),
                **({"engine_address": server_address(server),
                    "engine_details (entered by the user)": server.details,
                    "model_name_in_engine_reply": run_settings["reply_model"],
                    "max_output_tokens": run_settings["max_output"] or "set by the engine"} if server
                   else {"ollama_version": model_info.get("ollama_version", "")}),
                "num_ctx": run_settings["num_ctx"],
                "context_window_setting": run_settings["window_note"],
                "longest_input_tokens": run_settings["longest_input"],
                "model_max_context": model_info.get("max_context") or "",   # other engines report num_ctx only
                "respondents_at_once": run_settings["parallel"],
            }

        def _stop_now(done, message=None, reason="user"):
            message = message or f"Generation stopped after {done} respondent{'' if done == 1 else 's'}."
            if done == 0:   # nothing to save
                csv_path.unlink(missing_ok=True)
                update_job(job_id, status="stopped", stop_reason=reason,
                           message="Generation stopped before any respondent was finished, so there is no file.")
                return
            if csv_path.exists():
                _xp = DOWNLOADS_DIR / xlsx_filename
                _write_xlsx_with_manifest(csv_path, _xp, _manifest())
                csv_path.unlink(missing_ok=True)
                update_job(job_id, status="stopped", xlsx_path=str(_xp), message=message, stop_reason=reason)
            else:
                update_job(job_id, status="stopped", message=message, stop_reason=reason)

        EMPTY_STREAK_LIMIT = 10   # respondents in a row with no text at all before the run is stopped
        empty = {"streak": 0, "total": 0, "thinking_only": False}

        def _no_output_message(count, first_id, last_id, everyone=False):
            if empty["thinking_only"]:
                why, tip = "it wrote only thinking and no answer", \
                           "Try setting Reasoning (thinking) to Off, or choose another model."
            else:
                why, tip = "it returned no text at all", ("This usually means the model does not work with "
                                                          f"{engine}'s chat format (common with some Hugging Face "
                                                          "models). Try another model.")
            who = (f"any of the {count} respondents" if everyone
                   else f"{count} respondents in a row (respondents {first_id}–{last_id})")
            return f"{data.model_name} is not generating responses: {why} for {who}. {tip}"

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
        # It depends on the longest input, which Ollama measures below (_choose_window).
        thinks = bool(model_info.get("thinking")) and think_sent is not False
        model_max = model_info.get("max_context") or 0
        # Speed: small models answer several respondents at once; rows are still saved in order.
        parallel = min(max(data.parallel_requests or 1, 1), 16) if server else ollama_parallel_requests(data.model_name)
        run_settings.update(parallel=parallel)
        # At temperature 0 the model gives the same text every time, so a retry can't fix an
        # invalid answer: keep the first answer and move on.
        max_retries = 1 if float(data.temperature) == 0 else 5

        run_requests = RunRequests()
        halt = Event()   # an error ended the run: waiting respondents are not started

        def _stopped():
            return bool(JOBS.get(job_id, {}).get("stop_requested"))

        def _prepare_server():
            """Other engines: the window was set when the model was loaded there. Check that the longest input fits
            it, and give the answer (with the thinking) the same room as with Ollama."""
            _WORKER.requests = run_requests
            longest = max(respondents, key=lambda r: estimate_tokens(r["prompt"], len(r["images"] or {})))
            guess = estimate_tokens(longest["prompt"], len(longest["images"] or {}))
            window = model_info.get("context") or None
            limit = f" ({window:,} tokens)" if window else ""
            try:
                fields, size = prepare_server(server, data.model_name, think_sent, longest["prompt"], longest["images"])
            except InputTooLong as ex:
                raise RuntimeError(
                    f"Your longest input is {f'about {ex.tokens:,} tokens' if ex.tokens else 'too long'}, which does not "
                    f"fit the context window that {data.model_name} is loaded with in {engine}{limit}, so the run was not "
                    f"started. Load the model in {engine} with a larger context window, or shorten the stimuli, "
                    f"personas or instructions.") from None
            used = size or guess
            room = plan_context_window(None, used, 0, think_sent is not False)[0] - used
            if window:
                room = min(room, window - used)
                if room < 100:
                    raise RuntimeError(
                        f"Your longest input is {used:,} tokens and {data.model_name} is loaded in {engine} with a context "
                        f"window of {window:,}, which leaves no room for the answer, so the run was not started. Load it "
                        f"in {engine} with a larger context window.")
            run_settings.update(think_fields=fields, max_output=room, reply_model=_WORKER.reply_model)
            return window, f"set in {engine}" + ("" if window else " (size not reported)"), size

        def _choose_window():
            """Let the model read the longest input once: gives its exact size and the window for the run."""
            if server:
                return _prepare_server()
            _WORKER.requests = run_requests
            longest = max(respondents, key=lambda r: estimate_tokens(r["prompt"], len(r["images"] or {})))
            guess = estimate_tokens(longest["prompt"], len(longest["images"] or {}))
            first_window = plan_context_window(data.context_window, guess, model_max, thinks)[0]
            fitted = True
            try:
                call_ollama(data.model_name, longest["prompt"], 0, images=longest["images"], num_ctx=first_window,
                            think=think_sent, num_predict=1)
                size = _WORKER.input_tokens
                if size is not None and size < len(longest["prompt"].split()):
                    size = None   # an Ollama that cut it anyway: go by the estimate
            except InputTooLong as ex:
                size, fitted = ex.tokens, False
            window, note = plan_context_window(data.context_window, size or guess, model_max, thinks)
            if window < (size or guess) + 100 or (not fitted and window <= first_window):
                shown = f"{size:,}" if size else f"more than {first_window:,}"
                if model_max and window >= model_max:
                    raise RuntimeError(
                        f"Your longest input is {shown} tokens, but {data.model_name} can hold at most {model_max:,} "
                        f"tokens for the input, thinking and answer together, so the run was not started. Shorten the "
                        f"stimuli, personas or instructions, or choose a model with a larger context window.")
                limit = f" (this model allows up to {model_max:,})" if model_max else ""
                raise RuntimeError(
                    f"Your context window is {window:,} tokens, but your longest input is {shown} tokens and the model "
                    f"also needs room to answer, so the run was not started. Choose a larger context window in LLM "
                    f"Setup{limit}.")
            return window, note, size

        def _respond(r):
            if _stopped() or halt.is_set():
                return None
            _WORKER.requests = run_requests
            start_time = time.time()
            try:
                result = _ask(r)
                reason = "; ".join(_WORKER.retry_reasons)
                if max_retries == 1 and result[1] != "valid":
                    reason = "Not asked again: temperature is 0"
                read = _WORKER.input_tokens
                if read is None:
                    status = f"Not reported by {engine}"
                elif read < len(r["prompt"].split()):   # a word is at least one token: part of it was dropped
                    status = "Cut off: the model read only part of the input"
                else:
                    status = "Complete"
            except InputTooLong as ex:   # longer than the input that was measured (rare): only this respondent
                names = [f"Q{q.question_number}" for q in r["questions"]]
                result = {}, "error", names, 1, "(input too long: not sent to the model)", ""
                read, status = ex.tokens, "Too long: not sent to the model"
                reason = ""
            # Some engines think without returning the text, but count it (a few tokens are only its closing mark)
            thought = bool(result[5].strip()) or getattr(_WORKER, "thinking_tokens", 0) > 5
            return result, round(time.time() - start_time, 3), status, read, reason, thought

        def _ask_server(prompt, temperature, images):
            def send(limit):
                return call_server(server, data.model_name, prompt, temperature, images=images,
                                   think_fields=run_settings["think_fields"], max_tokens=limit)
            limit = run_settings["max_output"]
            try:
                return send(limit)
            except (InputTooLong, ServerRefused) as ex:
                # The input fits (checked before the run), so with a window the engine doesn't report, the room we
                # asked for the answer may be too much. Leave that to the engine from here on.
                if not limit or run_settings["num_ctx"] or getattr(ex, "status_code", 400) not in (400, 422):
                    raise
                reply = send(None)
                run_settings["max_output"] = None
                return reply

        def _ask(r):
            return get_valid_response_with_retries(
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
                ask=_ask_server if server else None,
            )

        executor = ThreadPoolExecutor(max_workers=parallel)
        try:
            choosing = executor.submit(_choose_window)
            while not choosing.done() and not _stopped():
                wait_for_futures([choosing], timeout=0.3)
            if _stopped():
                run_requests.cancel()
                _stop_now(0)
                return
            if choosing.exception() is not None:
                csv_path.unlink(missing_ok=True)
                raise choosing.exception()
            run_num_ctx, window_note, longest_input = choosing.result()
            run_settings.update(num_ctx=run_num_ctx, window_note=window_note, longest_input=longest_input)
            if server:
                reasoning_text = describe_server_think(think_sent, run_settings["think_fields"])

            futures = [executor.submit(_respond, r) for r in respondents]
            last_done_time = job_start_time
            completed, failure = 0, None

            for r, future in zip(respondents, futures):
                # No time limit: wait until this respondent is done, or until Stop or an error ends the run.
                # Then every respondent that did finish (also ones after a slow one) is still saved.
                while not future.done() and not _stopped() and failure is None:
                    wait_for_futures([future], timeout=0.3)
                if _stopped() or failure is not None:
                    run_requests.cancel()
                if not future.done():
                    continue
                if future.exception() is not None:
                    if failure is None and not _stopped():
                        failure = future.exception()
                        halt.set()
                    continue
                outcome = future.result()
                if outcome is None:   # the run ended before this respondent started
                    continue
                (answers, validation, invalid_questions, retry_count, raw_response, raw_thinking), seconds_taken, input_status, input_tokens, retry_reason, thought = outcome

                respondent_id = r["respondent_id"]
                condition_number = r["condition_number"]
                prompt = r["prompt"]
                last_prompt = prompt

                # History feeds the website's time estimate, so it records the time per
                # respondent as experienced (several run at once), not each request's own time.
                now = time.time()
                save_history_entry({
                    "timestamp": datetime.now().isoformat(),
                    "model_name": f"{data.model_name} ({engine})" if server else data.model_name,
                    "seconds_taken": round(now - last_done_time, 3),
                    "respondent_id": respondent_id,
                    "condition": condition_number
                })
                last_done_time = now

                if completed == 0:
                    notice = None if server else ollama_cpu_notice(data.model_name)
                    if server and think_sent is False and thought:
                        notice = (f"Reasoning (thinking) is set to Off, but {data.model_name} still thinks before it "
                                  f"answers. {engine} or this model did not follow the setting, so it takes longer.")
                    if notice:
                        update_job(job_id, speed_notice=notice)

                prompt_words = len(str(prompt).split())

                # No text at all from the model (even after its retries): the row is an error. Ten such
                # respondents in a row stop the run. Text that isn't in the answer format is fine: that
                # row is "invalid" and the run goes on.
                no_output = not str(raw_response).strip()
                if no_output:
                    validation = "error"
                    raw_response = "(no text from the model)"
                    empty["streak"] += 1; empty["total"] += 1
                    empty["thinking_only"] = bool(raw_thinking.strip())
                else:
                    empty["streak"] = 0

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
                    "retry_reason": retry_reason,
                    "seconds_taken": seconds_taken,
                    "prompt": prompt,
                    "prompt_words": prompt_words,
                    "num_ctx_used": run_num_ctx or "",
                    "input_status": input_status,
                    "input_tokens": input_tokens if input_tokens is not None else "",
                    "raw_response": str(raw_response).replace("\n", " | "),
                    "reasoning_effort": reasoning_text,
                    # Evidence from the model's own reply: did it actually return any thinking?
                    "thinking_used": "yes" if thought else "no",
                    "raw_thinking": _excel_cell(raw_thinking.replace("\n", " | ")),
                    "data_source": "LLM-synthetic",
                    "sedg_version": SEDG_VERSION,
                    "provider": engine.lower(),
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

                completed += 1
                if empty["streak"] >= EMPTY_STREAK_LIMIT:
                    run_requests.cancel()
                    halt.set()
                    _stop_now(completed, _no_output_message(empty["streak"], respondent_id - empty["streak"] + 1,
                                                        respondent_id) + " The run was stopped to save time.",
                              reason="no_output")
                    return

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

            if failure is not None and completed == 0:
                csv_path.unlink(missing_ok=True)
                raise failure
            if failure is not None:
                _stop_now(completed, f"{str(failure).rstrip('. ')}. The {completed} finished respondent"
                                     f"{' is' if completed == 1 else 's are'} in the file.", reason="error")
                return
            if completed < total_needed:
                _stop_now(completed)
                return
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        # A short run (fewer than 10 respondents) where the model never wrote anything is reported the same way
        if empty["total"] and empty["total"] == total_needed:
            _stop_now(total_needed, _no_output_message(total_needed, 1, total_needed, everyone=True),
                      reason="no_output")
            return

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
    if data.server:
        try:
            server_address(data.server)
        except ValueError as ex:
            return {"success": False, "message": str(ex)}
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
    import tkinter.font as tkfont
    from tkinter import ttk, messagebox
    import webbrowser

    OLLAMA_BASE = "http://localhost:11434"

    # Color palette: the SEDG website's design tokens (index.html :root)
    C = {
        "canvas":   "#f4f5f7",  "surface":  "#ffffff",  "surface2": "#f9fafb",  "surface3": "#f2f4f7",
        "border":   "#e4e7ec",  "border_strong": "#d0d5dd",  "border_hover": "#b6bdc8",
        "control":  "#848d9e",  "control_hover": "#667085",          # form-control borders (>= 3:1)
        "text":     "#101828",  "text2": "#344054",  "text3": "#475467",  "text4": "#667085",
        "accent":   "#2346c4",  "accent_hover": "#1d3aa6",  "accent_press": "#182f88",
        "accent_soft": "#eef3fd",  "accent_soft2": "#dde6fb",  "accent_border": "#b9cbf5",
        "ring":     "#cad3f1",  # the site's focus ring, rgba(35, 70, 196, 0.24) over white
        "success":  "#067647",  "success_bg": "#ecfdf3",  "success_border": "#abefc6",
        "danger":   "#b42318",  "danger_bg": "#fef3f2",  "danger_border": "#fecdca",
        "danger_hover_border": "#fda29b",  "danger_press": "#fee4e2",
        "info":     "#1d3aa6",  "info_bg": "#eef3fd",  "info_border": "#b9cbf5",
        "tip":      "#101828",  "tip_text": "#f2f4f7",
        "disabled_text": "#98a2b3",
    }

    # Model list / sizes
    # Recommended lightweight models: one per provider, its newest family in a small size (same list as the website)
    MODEL_SIZES = {
        "gemma4:e2b": "~4.6 GB", "qwen3.5:2b": "~2.7 GB", "llama3.2:3b": "~2.0 GB",
        "ministral-3:3b": "~3.0 GB", "phi4-mini:3.8b": "~2.5 GB", "granite4.2:3b": "~2.2 GB",
        "lfm3:1.7b": "~1.1 GB", "nemotron-3-nano:4b": "~2.8 GB", "deepseek-r1:8b": "~5.2 GB",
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

    # Port: the first free one. A second helper would answer the website instead of this one, so there is only one;
    # after an update the previous one may need a moment to close.
    def _startup_problem(title, text):
        root = tk.Tk()
        root.withdraw()
        messagebox.showwarning(title, text)
        sys.exit(0)

    _other = running_helper_port()
    for _ in range(10):
        if _other is None:
            break
        time.sleep(0.5)
        _other = running_helper_port()
    if _other is not None:
        _startup_problem("OLSEDG Helper is already open",
                         "Another OLSEDG Helper is already open on this computer. Use that one, or close it first and "
                         "then open this one again.")
    PORT = next((port for port in HELPER_PORTS if port_is_free(port)), None)
    if PORT is None:
        _startup_problem("OLSEDG Helper can't start",
                         f"Other programs are using the ports the helper needs ({', '.join(map(str, HELPER_PORTS))}). "
                         "Close one of them, or restart your computer, then open OLSEDG Helper again.")
    use_port(PORT)

    # FastAPI background server thread: starts uvicorn on that port
    # log_config=None disables uvicorn's formatter setup, which crashes on Windows
    # when running --windowed (no console) because sys.stdout is None
    config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="error", log_config=None)
    server = uvicorn.Server(config)
    Thread(target=server.run, daemon=True).start()

    # Drawing kit: anti-aliased shapes rendered in memory (no image files), so rounded corners, icons and the brand
    # mark look the same on macOS, Windows and Linux (Tk canvases are not anti-aliased on Windows or X11)
    _IMG = {}

    def _rgb(c):
        return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)

    def _rrect(x0, y0, x1, y1, r):
        """Inside test for a filled rounded rectangle."""
        def inside(x, y):
            if x < x0 or x > x1 or y < y0 or y > y1:
                return False
            dx = max(x0 + r - x, 0, x - (x1 - r))
            dy = max(y0 + r - y, 0, y - (y1 - r))
            return dx * dx + dy * dy <= r * r
        return inside

    def _stroke(points, w):
        """Inside test for a polyline stroked with round caps and joins."""
        hw = w / 2.0
        hw2 = hw * hw
        segs = list(zip(points, points[1:]))
        bx0 = min(p[0] for p in points) - hw; bx1 = max(p[0] for p in points) + hw
        by0 = min(p[1] for p in points) - hw; by1 = max(p[1] for p in points) + hw
        def inside(x, y):
            if x < bx0 or x > bx1 or y < by0 or y > by1:
                return False
            for (ax, ay), (bx, by) in segs:
                vx, vy = bx - ax, by - ay
                ll = vx * vx + vy * vy
                t = 0.0 if ll == 0 else max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / ll))
                dx, dy = ax + t * vx - x, ay + t * vy - y
                if dx * dx + dy * dy <= hw2:
                    return True
            return False
        return inside

    def _ring(cx, cy, r, w):
        lo, hi = max(r - w / 2.0, 0) ** 2, (r + w / 2.0) ** 2
        return lambda x, y: lo <= (x - cx) ** 2 + (y - cy) ** 2 <= hi

    def _disc(cx, cy, r):
        return lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 <= r * r

    def _bezier(p0, p1, p2, p3, n=10):
        out = []
        for i in range(n + 1):
            t = i / float(n); u = 1 - t
            out.append((u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
                        u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1]))
        return out

    def _raster(key, w, h, bg, layers, ss=None):
        """Render layers [(colour, inside(x, y))] over bg into a cached PhotoImage, supersampled 4x4 at 100-125%
        and 2x2 from 150% (device pixels are fine enough there; the pure-Python cost grows with S squared)."""
        img = _IMG.get(key)
        if img is not None:
            return img
        if ss is None:
            ss = 4 if S < 1.5 else 2
        bgc = _rgb(bg)
        cols = [(_rgb(c), f) for c, f in reversed(layers)]
        offs = [(i + 0.5) / ss for i in range(ss)]
        n = ss * ss
        rows = []
        for py in range(h):
            row = []
            for pxl in range(w):
                r = g = b = 0
                for oy in offs:
                    y = py + oy
                    for ox in offs:
                        x = pxl + ox
                        c = bgc
                        for col, f in cols:
                            if f(x, y):
                                c = col
                                break
                        r += c[0]; g += c[1]; b += c[2]
                row.append("#%02x%02x%02x" % ((r + n // 2) // n, (g + n // 2) // n, (b + n // 2) // n))
            rows.append("{" + " ".join(row) + "}")
        img = tk.PhotoImage(master=root, width=w, height=h)
        img.put(" ".join(rows), to=(0, 0))
        _IMG[key] = img
        return img

    def _icon_shapes(name, x0, y0, size):
        """Stroke icons on a 24-unit grid (the website's icon set), placed at (x0, y0) with the given size, as
        geometry: ("line", points, width) | ("ring", cx, cy, r, width) | ("disc", cx, cy, r)."""
        k = size / 24.0
        P = lambda pts: [(x0 + a * k, y0 + b * k) for a, b in pts]
        W = lambda w: max(1.0, w * k)
        L = []
        if name == "check":
            L.append(("line", P([(5, 12.5), (9.5, 17), (19, 7.5)]), W(2.4)))
        elif name == "alert":
            L.append(("ring", x0 + 12 * k, y0 + 12 * k, 9 * k, W(2.2)))
            L.append(("line", P([(12, 7.5), (12, 12.5)]), W(2.2)))
            L.append(("disc", x0 + 12 * k, y0 + 16.4 * k, W(2.2) / 2 + 0.15))
        elif name == "progress":
            for a, b in [((12, 3), (12, 6)), ((12, 18), (12, 21)), ((4.6, 4.6), (6.7, 6.7)),
                         ((17.3, 17.3), (19.4, 19.4)), ((3, 12), (6, 12)), ((18, 12), (21, 12)),
                         ((4.6, 19.4), (6.7, 17.3)), ((17.3, 6.7), (19.4, 4.6))]:
                L.append(("line", P([a, b]), W(2)))
        elif name == "refresh":
            import math
            arc = [(12 + 8.2 * math.cos(math.radians(a)), 12 + 8.2 * math.sin(math.radians(a)))
                   for a in range(20, 316, 8)] + [(12 + 8.2 * math.cos(math.radians(315)),
                                                  12 + 8.2 * math.sin(math.radians(315)))]
            L.append(("line", P(arc + [(21, 9.6)]), W(2)))
            L.append(("line", P([(21, 4.2), (21, 9.6), (15.6, 9.6)]), W(2)))
        elif name == "download":
            L.append(("line", P([(12, 4), (12, 15)]), W(2)))
            L.append(("line", P([(7, 10.5), (12, 15.5), (17, 10.5)]), W(2)))
            L.append(("line", P([(5, 20), (19, 20)]), W(2)))
        elif name == "box":
            L.append(("line", P([(12, 2.8), (20.2, 7.3), (20.2, 16.7), (12, 21.2), (3.8, 16.7),
                                 (3.8, 7.3), (12, 2.8)]), W(1.9)))
            L.append(("line", P([(4.2, 7.5), (12, 12), (19.8, 7.5)]), W(1.9)))
            L.append(("line", P([(12, 12), (12, 21)]), W(1.9)))
        elif name == "chevron":
            L.append(("line", P([(6, 9), (12, 15), (18, 9)]), W(2.4)))
        elif name == "up":
            L.append(("line", P([(12, 19.5), (12, 5)]), W(2.2)))
            L.append(("line", P([(6, 11), (12, 5), (18, 11)]), W(2.2)))
        return L

    def _shape_fn(sh):
        """Inside test for one shape from _icon_shapes / _brand_shapes."""
        if sh[0] == "line":
            return _stroke(sh[1], sh[2])
        if sh[0] == "ring":
            return _ring(*sh[1:])
        return _disc(*sh[1:])

    def _icon_layers(name, x0, y0, size, color):
        return [(color, _shape_fn(sh)) for sh in _icon_shapes(name, x0, y0, size)]

    def _icon(name, size, color, bg):
        return _raster(("icon", name, size, color, bg), size, size, bg, _icon_layers(name, 0, 0, size, color))

    def _tile(name, size, tile_fill, color, bg, radius=8, icon=16, tile_border=None):
        """The website's status tile: a rounded square with a centred icon."""
        s, r, i = px(size), px(radius), px(icon)
        layers = []
        if tile_border:
            layers.append((tile_border, _rrect(0, 0, s, s, r)))
            layers.append((tile_fill, _rrect(1, 1, s - 1, s - 1, max(r - 1, 0))))
        else:
            layers.append((tile_fill, _rrect(0, 0, s, s, r)))
        layers += _icon_layers(name, (s - i) / 2.0, (s - i) / 2.0, i, color) if name else []
        return _raster(("tile", name, s, r, i, tile_fill, color, bg, tile_border), s, s, bg, layers)

    def _brand_shapes(size):
        """SEDG brand mark: two overlapping people (32-unit viewBox) as [(colour, shape)], over a blue rounded square
        of radius 9 units."""
        k = size / 32.0
        P = lambda pts: [(a * k, b * k) for a, b in pts]
        p1 = _bezier((6.5, 24.5), (7.7, 21.3), (9.9, 19.7), (12.5, 19.7)) + \
            _bezier((12.5, 19.7), (15.1, 19.7), (17.3, 21.3), (18.5, 24.5))[1:]
        p2 = _bezier((19.5, 19.7), (22.1, 19.7), (24.3, 21.3), (25.5, 24.5))
        return [("#ffffff", ("ring", 12.5 * k, 13 * k, 4.2 * k, 2 * k)),
                (C["accent_border"], ("ring", 19.5 * k, 13 * k, 4.2 * k, 2 * k)),
                ("#ffffff", ("line", P(p1), 2 * k)),
                (C["accent_border"], ("line", P(p2), 2 * k))]

    def _brand_mark(size):
        layers = [(C["accent"], _rrect(0, 0, size, size, 9 * size / 32.0))]
        layers += [(c, _shape_fn(sh)) for c, sh in _brand_shapes(size)]
        return _raster(("brand", size), size, size, C["surface"], layers)

    # macOS: Tk 8.6 photo images have no HiDPI support (one image pixel per point, upscaled 2x on Retina), but Aqua
    # anti-aliases canvas items at device resolution. So there, the brand mark and the icon tiles are canvas items;
    # Windows and X11 canvases are not anti-aliased, so they keep the supersampled images.
    VEC = sys.platform == "darwin"

    def _cv_create(cv, kind, coords, **opts):
        """canvas.create_<kind> with the coordinates as one Tcl list: tkinter's cross-thread call path crashes on
        argument lists longer than 64 (a smooth rounded square has 80 coordinates)."""
        return cv.tk.call(cv._w, "create", kind, tuple(coords), *cv._options(opts))

    def _cv_rrect(cv, x0, y0, x1, y1, r, color):
        import math
        pts = []
        for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
            for i in range(10):
                a = math.radians(a0 + i * 10)
                pts += [cx + r * math.cos(a), cy + r * math.sin(a)]
        _cv_create(cv, "polygon", pts, fill=color, outline="")

    def _cv_shape(cv, sh, color):
        """Draw one shape from _icon_shapes / _brand_shapes; returns the item id."""
        if sh[0] == "line":
            return _cv_create(cv, "line", [c for p in sh[1] for c in p], fill=color, width=sh[2], capstyle="round",
                              joinstyle="round")
        elif sh[0] == "ring":
            cx, cy, r, w = sh[1:]
            return cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline=color, width=w)
        else:
            cx, cy, r = sh[1:]
            return cv.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, outline="")

    class Pic(tk.Canvas if VEC else tk.Label):
        """An icon tile or the brand mark: canvas items on macOS, a supersampled image elsewhere. Exact size."""
        def __init__(self, parent, **kw):
            bg = parent.cget("bg")
            if VEC:
                tk.Canvas.__init__(self, parent, bg=bg, bd=0, highlightthickness=0, width=1, height=1,
                                   takefocus=0, **kw)
            else:
                tk.Label.__init__(self, parent, bg=bg, bd=0, padx=0, pady=0, takefocus=0, **kw)

        def tile(self, name, size, tile_fill, color, bg, radius=8, icon=16, tile_border=None, text=None,
                 font=None):
            if not VEC:
                kw = {"text": text, "compound": "center", "font": font, "fg": color} if text else {}
                self.configure(image=_tile(name, size, tile_fill, color, bg, radius, icon, tile_border), bg=bg, **kw)
                return self
            s, r, i = px(size), px(radius), px(icon)
            self.delete("all")
            self.configure(width=s, height=s, bg=bg)
            if tile_border:
                _cv_rrect(self, 0, 0, s, s, r, tile_border)
                _cv_rrect(self, 1, 1, s - 1, s - 1, max(r - 1, 0), tile_fill)
            else:
                _cv_rrect(self, 0, 0, s, s, r, tile_fill)
            for sh in (_icon_shapes(name, (s - i) / 2.0, (s - i) / 2.0, i) if name else []):
                _cv_shape(self, sh, color)
            if text:
                self.create_text(s / 2.0, s / 2.0, text=text, font=font, fill=color, anchor="center")
            return self

        def icon(self, name, size, color, bg):
            """A bare stroke icon (button, badge): drawn once as tagged items, recoloured in place."""
            if not VEC:
                self.configure(image=_icon(name, size, color, bg), bg=bg)
                return self
            if getattr(self, "_ic_key", None) != (name, size):
                self._ic_key = (name, size)
                self.delete("all")
                self.configure(width=size, height=size)
                for sh in _icon_shapes(name, 0, 0, size):
                    self.addtag_withtag("ring" if sh[0] == "ring" else "fill", _cv_shape(self, sh, color))
            self.itemconfigure("fill", fill=color)
            self.itemconfigure("ring", outline=color)
            self.configure(bg=bg)
            return self

        def brand(self, size):
            if not VEC:
                self.configure(image=_brand_mark(size))
                return self
            self.delete("all")
            self.configure(width=size, height=size)
            _cv_rrect(self, 0, 0, size, size, 9 * size / 32.0, C["accent"])
            for c, sh in _brand_shapes(size):
                _cv_shape(self, sh, c)
            return self

    def _corner(r, bands, outer, which):
        """One corner of a rounded box made of nested bands [(inset, colour), ...], outermost first."""
        ox = r if which in ("tr", "br") else 0
        oy = r if which in ("bl", "br") else 0
        d = 2 * r
        layers = []
        for inset, color in bands:
            f = _rrect(inset, inset, d - inset, d - inset, max(r - inset, 0))
            layers.append((color, lambda x, y, f=f: f(x + ox, y + oy)))
        return _raster(("corner", r, bands, outer, which), r, r, outer, layers)

    def _descendants(w):
        out = [w]
        for c in w.winfo_children():
            out.extend(_descendants(c))
        return out

    # Widget kit: rounded boxes, buttons, step links, fields, badges, status cards and a progress bar, built from
    # Frames and Labels with explicit colours (tk.Button ignores colours on macOS; ttk themes differ per platform)
    class RoundBox(tk.Frame):
        """A rounded box whose size follows its content. self.body spans the box; anti-aliased corner images and
        edge lines are laid over the body's edges. The box is a set of nested bands [(inset, colour), ...],
        outermost first, the last one being the fill: e.g. a focus ring, a gap, a border and the fill.
        Simple boxes give fill / border / bw instead; recolor() changes them, or the bands, or outer (the colour
        behind the corners)."""
        def __init__(self, parent, radius, fill=None, border=None, outer=None, bw=1, bands=None):
            outer = outer or parent.cget("bg")
            super().__init__(parent, bg=outer, bd=0, highlightthickness=0, takefocus=0)
            self.r, self.outer = radius, outer
            self._simple = (fill, border or fill, bw)
            self.bands = tuple(bands) if bands else self._bands(*self._simple)
            self.body = tk.Frame(self, bg=self.fill, bd=0, highlightthickness=0, takefocus=0)
            self.body.grid(row=0, column=0, rowspan=3, columnspan=3, sticky="nsew")
            self.columnconfigure(1, weight=1)
            self.rowconfigure(1, weight=1)
            self._corners = {}
            for k, (row, col, st) in {"tl": (0, 0, "nw"), "tr": (0, 2, "ne"),
                                       "bl": (2, 0, "sw"), "br": (2, 2, "se")}.items():
                lb = tk.Label(self, bd=0, highlightthickness=0, padx=0, pady=0, takefocus=0, bg=outer)
                lb.grid(row=row, column=col, sticky=st)
                self._corners[k] = lb
            self._lines = []
            self._paint()

        @staticmethod
        def _bands(fill, border, bw):
            return ((0, border), (bw, fill)) if bw and border != fill else ((0, fill),)

        @property
        def fill(self):
            return self.bands[-1][1]

        def _paint(self):
            tk.Frame.configure(self, bg=self.outer)
            self.body.configure(bg=self.fill)
            for k, lb in self._corners.items():
                lb.configure(image=_corner(self.r, self.bands, self.outer, k), bg=self.outer)
            # straight edges: one line per band and side, offset by the band's inset
            need = []
            for (off, color), (nxt, _) in zip(self.bands, self.bands[1:]):
                if nxt > off:
                    t = nxt - off
                    need += [(0, 1, "new", {"pady": (off, 0)}, {"height": t, "width": 1}, color),
                             (2, 1, "sew", {"pady": (0, off)}, {"height": t, "width": 1}, color),
                             (1, 0, "nsw", {"padx": (off, 0)}, {"width": t, "height": 1}, color),
                             (1, 2, "nse", {"padx": (0, off)}, {"width": t, "height": 1}, color)]
            while len(self._lines) < len(need):
                self._lines.append(tk.Frame(self, bd=0, highlightthickness=0, takefocus=0))
            for fr, spec in zip(self._lines, need + [None] * (len(self._lines) - len(need))):
                if spec is None:
                    fr.grid_remove()
                    continue
                row, col, st, pad, size, color = spec
                fr.configure(bg=color, **size)
                fr.grid(row=row, column=col, sticky=st, **pad)

        def recolor(self, fill=None, border=None, outer=None, bw=None, bands=None):
            if bands is None:
                f, b, w = self._simple
                self._simple = (fill or f, border or b, w if bw is None else bw)
                bands = self._bands(*self._simple)
            bands = tuple(bands)
            if bands != self.bands or (outer and outer != self.outer):
                self.bands, self.outer = bands, outer or self.outer
                self._paint()

    IX_TAG = "OlsedgHover"

    class _Ix:
        """Pointer and keyboard behaviour shared by the custom controls: hover, press, focus, disabled."""
        def _ix_init(self, parts, cursor="hand2"):
            self.hover = self.pressed = self.focused = self.disabled = self.busy = False
            self._parts = parts
            for w in parts:
                w._ix = self
                if IX_TAG not in w.bindtags():
                    w.bindtags((IX_TAG,) + tuple(w.bindtags()))
                try:
                    w.configure(cursor=cursor)
                except tk.TclError:
                    pass

        def _set_hover(self, on):
            if on != self.hover:
                self.hover = on
                self._redraw()

        def _check_hover(self):
            try:
                if not self.winfo_exists():
                    return
                w = self.winfo_containing(*self.winfo_pointerxy())
            except (tk.TclError, KeyError):
                w = None
            self._set_hover(w is not None and (str(w) + ".").startswith(str(self) + "."))

        def _press(self, on):
            if self.disabled and on:
                return
            if on != self.pressed:
                self.pressed = on
                self._redraw()

        def _set_focus(self, on):
            self.focused = on
            self._redraw()

        def _key_activate(self, e=None):
            if self.disabled:
                return "break"
            self._press(True)
            root.after(110, lambda s=self: s.winfo_exists() and s._press(False))   # root's: survives destroy
            self.invoke()
            return "break"

        def _bind_keys(self, widget):
            widget.configure(takefocus=1)
            for seq in ("<Return>", "<KP_Enter>", "<space>"):
                widget.bind(seq, self._key_activate)
            widget.bind("<FocusIn>", lambda e: self._set_focus(True))
            widget.bind("<FocusOut>", lambda e: self._set_focus(False))

        def invoke(self):
            if not self.disabled and self.command:
                self.command()

    def _ix_event(e, kind):
        o = getattr(e.widget, "_ix", None)
        if o is None:
            return
        try:
            if kind == "enter":
                o._set_hover(True)
            elif kind == "leave":
                root.after(15, o._check_hover)   # root's: a list rebuild can destroy o
            elif kind == "press":
                o._press(True)
            elif kind == "release":
                was = o.pressed
                o._press(False)
                # hit-test against the whole control: the release goes to the part that got the press (text, icon)
                x = e.x + e.widget.winfo_rootx() - o.winfo_rootx()
                y = e.y + e.widget.winfo_rooty() - o.winfo_rooty()
                inside = 0 <= x < o.winfo_width() and 0 <= y < o.winfo_height()
                if was and inside:
                    o.invoke()
        except tk.TclError:
            pass

    # Button colours per kind and state: (fill, border, text)
    BTN = {
        "primary": {
            "normal": (C["accent"], C["accent"], "#ffffff"),
            "hover": (C["accent_hover"], C["accent_hover"], "#ffffff"),
            "press": (C["accent_press"], C["accent_press"], "#ffffff"),
            "busy": (C["accent_soft2"], C["accent_border"], C["accent"]),
            "disabled": ("#a7b5e7", "#a7b5e7", "#ffffff"),
        },
        "secondary": {
            "normal": (C["surface"], C["border_strong"], C["text2"]),
            "hover": (C["surface2"], C["border_hover"], C["text"]),
            "press": (C["surface3"], C["border_hover"], C["text"]),
            "busy": (C["surface3"], C["border_strong"], C["text3"]),
            "disabled": (C["surface"], C["border"], C["disabled_text"]),
        },
        "danger": {
            "normal": (C["surface"], C["danger_border"], C["danger"]),
            "hover": (C["danger_bg"], C["danger_hover_border"], C["danger"]),
            "press": (C["danger_press"], C["danger_hover_border"], C["danger"]),
            "busy": (C["danger_bg"], C["danger_border"], C["danger"]),
            "disabled": (C["surface"], C["border"], C["disabled_text"]),
        },
    }

    class Button(RoundBox, _Ix):
        """Rounded button: primary (solid accent), secondary (white, border) or danger (quiet, red text).
        Keyboard: Tab to focus (2px accent ring), Return or Space to press. state: normal | disabled | busy."""
        def __init__(self, parent, text, command=None, kind="secondary", size="md", icon=None, widths=()):
            bg = parent.cget("bg")
            self.kind, self.icon, self.bgc, self.command = kind, icon, bg, command
            self.h = px(38) if size == "md" else px(32)
            self.font = F["btn"] if size == "md" else F["btn_sm"]
            self.isz = px(16) if size == "md" else px(14)
            fill, border, fg = BTN[kind]["normal"]
            super().__init__(parent, radius=px(8) + RP, outer=bg, bands=self._ring_bands(fill, border))
            fb = self.body
            pad = px(14) + RP if size == "md" else px(11) + RP
            ls = self.font.metrics("linespace")
            top = max(0, (self.h - ls) // 2) + RP
            self.lbl = tk.Label(fb, text=text, font=self.font, bd=0, padx=0, pady=0, bg=fill, fg=fg)
            self.ic = None
            if icon:
                self.ic = Pic(fb)
                self.ic.grid(row=0, column=0)
            self.lbl.grid(row=0, column=1 if icon else 0, pady=(top, self.h - ls - top + 2 * RP))
            self._pad = pad
            self._wmax = max((self.font.measure(t) for t in widths), default=0)
            self._layout()
            self._ix_init(_descendants(self))
            self._bind_keys(self)
            self._redraw()

        def _layout(self):
            """Side padding. With reserved label widths the button keeps one size and its content stays centred."""
            extra = max(0, self._wmax - self.font.measure(self.lbl.cget("text")))
            lead, pad = extra // 2, self._pad
            if self.ic:
                self.ic.grid_configure(padx=(pad - px(2) + lead, px(7)))
                self.lbl.grid_configure(padx=(0, pad + extra - lead))
            else:
                self.lbl.grid_configure(padx=(pad + lead, pad + extra - lead))

        def _key(self):
            if self.busy:
                return "busy"
            if self.disabled:
                return "disabled"
            if self.pressed:
                return "press"
            return "hover" if self.hover else "normal"

        def _ring_bands(self, fill, border, focused=False):
            """Focus ring (2px accent, 1px gap) around a 1px border and the fill."""
            return ((0, C["accent"] if focused else self.bgc), (px(2), self.bgc), (RP, border), (RP + 1, fill))

        def _redraw(self):
            fill, border, fg = BTN[self.kind][self._key()]
            self.recolor(bands=self._ring_bands(fill, border, self.focused))
            self.lbl.configure(bg=fill, fg=fg)
            if self.ic:
                self.ic.icon(self.icon, self.isz, fg, fill)

        def configure(self, cnf=None, **kw):
            kw.update(cnf or {})
            if "text" in kw:
                self.lbl.configure(text=kw.pop("text"))
                self._layout()
            if "command" in kw:
                self.command = kw.pop("command")
            if "state" in kw:
                st = kw.pop("state")
                self.busy, self.disabled = st == "busy", st in ("disabled", "busy")
                if self.disabled:
                    self.pressed = False
                tk.Frame.configure(self, takefocus=0 if self.disabled else 1)
                cur = "watch" if self.busy else ("" if self.disabled else "hand2")
                for w in self._parts:
                    try:
                        w.configure(cursor=cur)
                    except tk.TclError:
                        pass
                self._redraw()
            if kw:
                return tk.Frame.configure(self, **kw)
        config = configure

    class NavStep(RoundBox, _Ix):
        """The website's numbered step link: number chip + label; the current step is accent-tinted."""
        def __init__(self, parent, num, text, command):
            bg = parent.cget("bg")
            self.bgc, self.command, self.current = bg, command, False
            super().__init__(parent, radius=px(8), fill=bg, border=bg, outer=bg, bw=px(2))
            h = px(36)
            ls = F["nav"].metrics("linespace")
            self.num = num
            self.chip = Pic(self.body)
            self.chip.grid(row=0, column=0, padx=(px(8), px(7)))
            self.lbl = tk.Label(self.body, text=text, font=F["nav"], bd=0, padx=0, pady=0)
            self.lbl.grid(row=0, column=1, padx=(0, px(10)), pady=((h - ls) // 2, h - ls - (h - ls) // 2))
            self._ix_init(_descendants(self))
            self._bind_keys(self)
            self._redraw()

        def set_current(self, on):
            self.current = on
            self._redraw()

        def _redraw(self):
            if self.current:
                fill, fg, chip, chip_fg = C["accent_soft"], C["accent"], C["accent"], "#ffffff"
            elif self.hover or self.pressed:
                fill, fg, chip, chip_fg = C["surface3"], C["text"], C["border"], C["text2"]
            else:
                fill, fg, chip, chip_fg = self.bgc, C["text3"], C["surface3"], C["text3"]
            self.recolor(fill=fill, border=C["accent"] if self.focused else fill)
            self.chip.tile(None, 20, chip, chip_fg, fill, radius=6, text=str(self.num), font=F["chip"])
            self.lbl.configure(bg=fill, fg=fg)

    class Field(RoundBox, _Ix):
        """The website's form control frame: 8px radius, control-border, hover border, accent focus ring."""
        def __init__(self, parent):
            bg = parent.cget("bg")
            self.bgc, self.command = bg, None
            super().__init__(parent, radius=px(8) + RP, outer=bg,
                             bands=((0, bg), (RP, C["control"]), (RP + 1, C["surface"])))
            self.inner = self.body

        def attach(self, widget, cursor):
            self._ix_init(_descendants(self), cursor=cursor)
            # a press anywhere in the box (its padding included) focuses the control, as on the web
            for w in _descendants(self):
                if w is not widget:
                    w.bind("<ButtonPress-1>", lambda e: self._focus_from(widget, e), add="+")
            widget.bind("<FocusIn>", lambda e: self._set_focus(True), add="+")
            widget.bind("<FocusOut>", lambda e: self._set_focus(False), add="+")
            self._redraw()

        def _focus_from(self, widget, e):
            try:
                widget.focus_set()
                if isinstance(widget, tk.Entry):
                    widget.icursor(widget.index(f"@{e.x_root - widget.winfo_rootx()}"))
                    widget.selection_clear()
            except tk.TclError:
                pass
            return "break"

        def _redraw(self):
            # focus: the site's ring (1px accent outside the accent border, then a soft 3px halo)
            if self.focused:
                bands = ((0, C["ring"]), (RP - 1, C["accent"]), (RP + 1, C["surface"]))
            else:
                bands = ((0, self.bgc), (RP, C["control_hover"] if self.hover else C["control"]),
                         (RP + 1, C["surface"]))
            self.recolor(bands=bands)

    class Badge(RoundBox):
        """Small status badge (download size, installed)."""
        KINDS = {"neutral": (C["surface3"], C["border"], C["text3"]),
                 "success": (C["success_bg"], C["success_border"], C["success"])}

        def __init__(self, parent):
            bg = parent.cget("bg")
            super().__init__(parent, radius=px(6), fill=C["surface3"], border=C["border"], outer=bg)
            self.ic = Pic(self.body)
            self.lbl = tk.Label(self.body, font=F["sm_m"], bd=0, padx=0, pady=0)
            self.lbl.grid(row=0, column=1, padx=px(8), pady=px(3))

        def set(self, kind, text, icon=None):
            fill, border, fg = self.KINDS[kind]
            self.recolor(fill=fill, border=border)
            self.lbl.configure(text=text, bg=fill, fg=fg)
            if icon:
                self.ic.icon(icon, px(13), fg, fill)
                self.ic.grid(row=0, column=0, padx=(px(7), 0))
                self.lbl.grid_configure(padx=(px(5), px(8)))
            else:
                self.ic.grid_remove()
                self.lbl.grid_configure(padx=px(8))

    class StatusCard(RoundBox):
        """The website's status card: a tinted, bordered box with an icon tile, a title, a detail line and an
        optional link. Hidden while empty (the owner grids it once; clear() / set() hide and show it)."""
        KINDS = {"success": (C["success_bg"], C["success_border"], C["success"], "check"),
                 "error": (C["danger_bg"], C["danger_border"], C["danger"], "alert"),
                 "progress": (C["info_bg"], C["info_border"], C["info"], "progress"),
                 "note": (C["surface3"], C["border_strong"], C["text3"], "check"),
                 "update": (C["info_bg"], C["info_border"], C["info"], "download")}

        def __init__(self, parent):
            bg = parent.cget("bg")
            super().__init__(parent, radius=px(10), fill=C["surface2"], border=C["border"], outer=bg)
            b = self.body
            self.url = None
            self.tile = Pic(b)
            # the text column starts px(2) in, so title, detail and the link's words (inside its 2px focus ring) align
            self.tile.grid(row=0, column=0, rowspan=3, sticky="n", padx=(px(12), px(8)), pady=(px(12), 0))
            ls = F["body_b"].metrics("linespace")
            self.title = tk.Label(b, font=F["body_b"], justify="left", anchor="w", bd=0, padx=0, pady=0)
            self.title.grid(row=0, column=1, sticky="ew", padx=(px(2), px(14)),
                            pady=(px(12) + max(0, (px(28) - ls) // 2), 0))
            self.detail = tk.Label(b, font=F["sm"], justify="left", anchor="w", bd=0, padx=0, pady=0)
            self.detail.grid(row=1, column=1, sticky="ew", padx=(px(2), px(14)), pady=(px(3), 0))
            # link: the arrow and the words are separate labels, so only the words are underlined (as on the web)
            self.link = tk.Frame(b, bd=0, takefocus=1, highlightthickness=px(2), highlightcolor=C["accent"],
                                 highlightbackground=C["surface"], bg=C["surface"], cursor="hand2")
            self.link_arrow = tk.Label(self.link, font=F["sm"], bd=0, padx=0, pady=0, cursor="hand2",
                                       fg=C["accent"], bg=C["surface"])
            self.link_text = tk.Label(self.link, font=F["sm_link"], bd=0, padx=0, pady=0, cursor="hand2",
                                      fg=C["accent"], bg=C["surface"])
            self.link_arrow.pack(side="left")
            self.link_text.pack(side="left")
            self.link.grid(row=2, column=1, sticky="w", padx=(0, px(14)), pady=(px(4), 0))
            b.rowconfigure(3, minsize=px(12))
            b.columnconfigure(1, weight=1)
            self.link.bind("<Return>", self._open)
            self.link.bind("<space>", self._open)
            for lb in (self.link_arrow, self.link_text):
                lb.bind("<Button-1>", self._open)
                lb.bind("<Enter>", lambda e: self._link_fg(C["accent_press"]))
                lb.bind("<Leave>", lambda e: self._link_fg(C["accent"]))
            b.bind("<Configure>", self._wrap)

        def _link_fg(self, color):
            self.link_arrow.configure(fg=color)
            self.link_text.configure(fg=color)

        def _open(self, e=None):
            if self.url:
                webbrowser.open(self.url)
            return "break"

        def _wrap(self, e=None):
            wl = max(px(120), self.body.winfo_width() - px(12 + 28 + 10 + 14))
            self.title.configure(wraplength=wl)
            self.detail.configure(wraplength=wl)

        def set(self, kind, title, detail="", link="", url=None):
            # the website's .preview-box: white card, 1px status border, status-tinted tile, neutral title
            fill, border, fg, icon = self.KINDS[kind]
            sf = C["surface"]
            self.recolor(fill=sf, border=border)
            self.tile.tile(icon, 28, fill, fg, sf)
            self.title.configure(text=title, fg=C["text"], bg=sf)
            self.detail.configure(text=detail, fg=C["text2"], bg=sf)
            if detail:
                self.detail.grid()
            else:
                self.detail.grid_remove()
            self.url = url
            arrow, sep, words = link.partition("  ")
            if not sep:
                arrow, words = "", link
            self.link.configure(bg=sf, highlightbackground=sf)
            self.link_arrow.configure(text=arrow + sep, bg=sf)
            self.link_text.configure(text=words, bg=sf)
            if link:
                self.link.grid()
            else:
                self.link.grid_remove()
            if self.body.winfo_width() <= 1:
                w = self.master.winfo_width()
                wl = max(px(120), (w if w > 1 else px(460)) - px(12 + 28 + 10 + 14 + 8))
                self.title.configure(wraplength=wl)
                self.detail.configure(wraplength=wl)
            self.grid()

        def clear(self):
            self.title.configure(text="")
            self.url = None
            self.grid_remove()

    def _ring_box(bg, fill, border, focused):
        """Bands for a control with a focus ring: 2px accent ring, 1px gap, 1px border, fill (as Button)."""
        return ((0, C["accent"] if focused else bg), (px(2), bg), (RP, border), (RP + 1, fill))

    class HeadAction(RoundBox, _Ix):
        """The header's update control. Quiet text while it only reports (checking, running from source, a download
        in progress); a small button when a click does something: quiet for "Up to date" (re-check), accent-tinted
        for "Update available" (the one state that asks for action), secondary for the retry. Only the clickable
        states take keyboard focus and show the hand cursor."""
        STYLES = {
            "quiet": {"normal": (C["surface"], C["surface"], C["text3"]),
                      "hover": (C["surface3"], C["surface3"], C["text2"]),
                      "press": (C["border"], C["border"], C["text"])},
            "action": {"normal": (C["accent_soft"], C["accent_border"], C["accent"]),
                       "hover": (C["accent_soft2"], C["accent_border"], C["accent_press"]),
                       "press": (C["accent_soft2"], C["accent"], C["accent_press"])},
            "secondary": {k: BTN["secondary"][k] for k in ("normal", "hover", "press")},
        }

        def __init__(self, parent, command):
            bg = parent.cget("bg")
            self.bgc, self.command = bg, command
            self.style, self.icon, self.icon_color, self.clickable = "quiet", None, None, False
            self.h = px(30)
            super().__init__(parent, radius=px(8) + RP, outer=bg, bands=_ring_box(bg, bg, bg, False))
            self.ic = Pic(self.body)
            self.lbl = tk.Label(self.body, text="", font=F["sm"], bd=0, padx=0, pady=0)
            self.lbl.grid(row=0, column=1)
            self._ix_init(_descendants(self), cursor="")
            self._bind_keys(self)
            self.show("")

        @staticmethod
        def _metrics(style, clickable):
            font = F["sm"] if style == "quiet" else F["btn_sm"]
            # plain text sits on the header's right margin; a button's border does
            pad = (px(10) if style != "quiet" else px(8) if clickable else 0) + RP
            return font, pad

        @classmethod
        def width_for(cls, text, style="quiet", icon=None, clickable=False):
            """The width show() gives the control for these arguments, without showing them."""
            font, pad = cls._metrics(style, clickable)
            return font.measure(text) + 2 * pad + (px(14) + px(4) if icon else 0)

        def show(self, text, style="quiet", icon=None, icon_color=None, clickable=False):
            self.style, self.icon, self.icon_color, self.clickable = style, icon, icon_color, clickable
            self.disabled = not clickable
            if self.disabled:
                self.pressed = False
            font, pad = self._metrics(style, clickable)
            ls = font.metrics("linespace")
            top = max(0, (self.h - ls) // 2) + RP
            self.lbl.configure(text=text, font=font)
            if icon:
                self.ic.grid(row=0, column=0, padx=(pad - px(2), px(6)))
                self.lbl.grid_configure(padx=(0, pad), pady=(top, self.h - ls - top + 2 * RP))
            else:
                self.ic.grid_remove()
                self.lbl.grid_configure(padx=(pad, pad), pady=(top, self.h - ls - top + 2 * RP))
            tk.Frame.configure(self, takefocus=1 if clickable else 0)
            for w in self._parts:
                try:
                    w.configure(cursor="hand2" if clickable else "")
                except tk.TclError:
                    pass
            self._redraw()

        def _redraw(self):
            st = self.STYLES[self.style]
            key = ("press" if self.pressed else "hover" if self.hover else "normal") if self.clickable else "normal"
            fill, border, fg = st[key]
            self.recolor(bands=_ring_box(self.bgc, fill, border, self.focused and self.clickable))
            self.lbl.configure(bg=fill, fg=fg)
            if self.icon:
                self.ic.icon(self.icon, px(14), self.icon_color or fg, fill)

    class Choice(RoundBox, _Ix):
        """A row to pick (a suggested model name and its size): white with a 1px border, hover tint, the same focus
        ring and keys as Button. A long name wraps instead of being cut. Rows given the same group list share one
        layout: when any row's size no longer fits beside its name, every row puts its size under the name."""
        COLORS = {"normal": (C["surface"], C["border_strong"]), "hover": (C["surface2"], C["border_hover"]),
                  "press": (C["surface3"], C["border_hover"])}

        def __init__(self, parent, text, detail, command, group=None):
            bg = parent.cget("bg")
            self.bgc, self.command = bg, command
            self.group = group if group is not None else []
            self.group.append(self)
            self._full = None
            super().__init__(parent, radius=px(8) + RP, outer=bg, bands=_ring_box(bg, C["surface"], C["border"], False))
            b = self.body
            b.columnconfigure(0, weight=1)
            self.lbl = tk.Label(b, text=text, font=F["sm"], fg=C["text"], bd=0, padx=0, pady=0, anchor="w",
                                justify="left")
            self.det = tk.Label(b, text=detail, font=F["xs"], fg=C["text3"], bd=0, padx=0, pady=0)
            self._stacked = None
            self._place(False)
            self._ix_init(_descendants(self))
            self._bind_keys(self)
            b.bind("<Configure>", self._wrap)
            self._redraw()

        def _place(self, stacked):
            """The size beside the name, or under it when the row is too narrow for both on one line."""
            if stacked == self._stacked:
                return
            self._stacked = stacked
            v, e = px(7) + RP, px(12) + RP
            if stacked:
                self.lbl.grid(row=0, column=0, columnspan=2, sticky="ew", padx=(e, e),
                              pady=(v, 0 if self.det.cget("text") else v))
                self.det.grid(row=1, column=0, columnspan=2, sticky="w", padx=(e, e), pady=(px(2), v))
            else:
                self.lbl.grid(row=0, column=0, columnspan=1, sticky="ew", padx=(e, px(10)), pady=(v, v))
                self.det.grid(row=0, column=1, columnspan=1, sticky="e", padx=(0, e), pady=0)
            if not self.det.cget("text"):
                self.det.grid_remove()

        def _side(self):
            return self.det.winfo_reqwidth() + px(10) if self.det.cget("text") else 0

        def _wrap(self, e):
            self._full = e.width - 2 * (px(12) + RP)
            rows = [c for c in self.group if c._full is not None and c.winfo_exists()]
            # (a row without a size only wraps its name: it never needs the stacked layout)
            stacked = any(c._side() and F["sm"].measure(c.lbl.cget("text")) > c._full - c._side() for c in rows)
            for c in rows:
                c._place(stacked)
                c.lbl.configure(wraplength=max(px(120), c._full - (0 if stacked else c._side())))

        def _redraw(self):
            fill, border = self.COLORS["press" if self.pressed else "hover" if self.hover else "normal"]
            self.recolor(bands=_ring_box(self.bgc, fill, border, self.focused))
            self.lbl.configure(bg=fill)
            self.det.configure(bg=fill)

    class VScroll:
        """Vertical scrolling for a step's body, as in the model list: the thin scrollbar only appears when the
        content overflows, the wheel scrolls it while the pointer is over it, and keyboard focus scrolls the
        focused control into view."""
        def __init__(self, frame, tab):
            self.frame, self.tab, self.over, self.acc = frame, tab, False, [0]
            # scroll increment 1px: reveal() scrolls to exact positions (a larger increment snaps the view to it)
            self.canvas = tk.Canvas(frame, bg=frame.cget("bg"), highlightthickness=0, bd=0, height=1,
                                    yscrollincrement=1, takefocus=0)
            self.vsb = ttk.Scrollbar(frame, orient="vertical", command=self.canvas.yview,
                                     style="Thin.Vertical.TScrollbar")
            self.canvas.configure(yscrollcommand=self.vsb.set)
            self.canvas.pack(side="left", fill="both", expand=True)
            self.inner = tk.Frame(self.canvas, bg=frame.cget("bg"))
            self.item = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
            self.canvas.bind("<Configure>", self._on_canvas)
            self.inner.bind("<Configure>", lambda e: self.sync())

        def _on_canvas(self, e):
            self.canvas.itemconfig(self.item, width=e.width)
            self.sync()

        def sync(self):
            h = self.inner.winfo_reqheight()
            self.canvas.configure(scrollregion=(0, 0, self.canvas.winfo_width(), h))
            over = h > self.canvas.winfo_height() > 1
            if over != self.over:
                self.over = over
                if over:
                    self.vsb.pack(side="right", fill="y", padx=(px(8), 0), pady=px(8), before=self.canvas)
                else:
                    self.vsb.pack_forget()
            if not over:
                self.canvas.yview_moveto(0)

        def contains(self, w):
            return w is not None and (str(w) + ".").startswith(str(self.frame) + ".")

        def wheel(self, e):
            if _cur[0] != self.tab or not self.over:
                return
            try:
                if not self.contains(root.winfo_containing(e.x_root, e.y_root)):
                    return
            except (tk.TclError, KeyError):
                return
            n = _wheel_steps(e, self.acc)
            if n:
                self.canvas.yview_scroll(n * px(20), "units")
            return "break"

        def reveal(self, first, last=None):
            """Scroll so first..last (widgets inside) are in view; when they don't fit, show the top of first."""
            def go():
                try:
                    if not first.winfo_exists():
                        return
                    self.canvas.update_idletasks()   # the new content's size, and whether it now overflows
                    self.sync()
                    if not self.over:
                        return
                    self.canvas.update_idletasks()   # positions once the scrollbar has narrowed the content
                    H = self.inner.winfo_reqheight()
                    if H <= 0:
                        return
                    m = px(8)
                    y0 = self.inner.winfo_rooty()
                    ftop = first.winfo_rooty()
                    # the margin above first stops at the bottom of whatever is above it, so the view never
                    # starts partway through a line of text
                    above = [w.winfo_rooty() + w.winfo_height() for w in first.master.winfo_children()
                             if w is not first and w.winfo_ismapped()
                             and w.winfo_rooty() + w.winfo_height() <= ftop]
                    top = max([ftop - m] + above) - y0
                    end = last if last is not None and last.winfo_ismapped() else first
                    bot = end.winfo_rooty() - y0 + end.winfo_height() + m
                    view = self.canvas.winfo_height()
                    a, b = self.canvas.yview()
                    if top < a * H or bot - top > view:
                        self.canvas.yview_moveto(max(0, top) / H)
                    elif bot > b * H:
                        self.canvas.yview_moveto((bot - view) / H)
                except tk.TclError:
                    pass
            root.after_idle(go)

    def _wheel_steps(e, acc):
        """Scroll units for one wheel event: Windows (delta 120), macOS (small deltas), X11 (Button-4/5).
        acc carries the Windows remainder between events. None for a horizontal swipe (Shift)."""
        if e.state & 0x1 and e.num not in (4, 5):
            return None   # Shift-wheel: a horizontal trackpad swipe (macOS) or Shift-scroll
        if e.num == 4:
            return -1
        if e.num == 5:
            return 1
        if sys.platform == "darwin":
            return max(-3, min(3, -e.delta))   # one delta unit is one step; cap momentum bursts
        # Windows: 120 per notch, precision touchpads send small deltas; accumulate to whole units
        acc[0] += e.delta
        k = int(acc[0] / 120)
        acc[0] -= k * 120
        return -k

    class AutoLabel(tk.Label):
        """A gridded label that takes no space while its text is empty."""
        def configure(self, cnf=None, **kw):
            r = tk.Label.configure(self, cnf, **kw)
            if "text" in kw:
                if kw["text"]:
                    self.grid()
                else:
                    self.grid_remove()
            return r
        config = configure

    class Progress(tk.Canvas):
        """Determinate 8px progress bar (rounded track + accent fill); bar["value"] = 0..100 like ttk.Progressbar."""
        def __init__(self, parent):
            self.bgc = parent.cget("bg")
            self.h = px(8)
            super().__init__(parent, height=self.h, bg=self.bgc, highlightthickness=0, bd=0, takefocus=0)
            self.v = 0
            self.bind("<Configure>", lambda e: self._draw())

        def _cap(self, side, color, bg):
            h = self.h
            f = _rrect(0, 0, h, h, h / 2.0)
            ox = h / 2.0 if side == "r" else 0
            return _raster(("cap", h, side, color, bg), h // 2, h, bg, [(color, lambda x, y: f(x + ox, y))])

        def _draw(self):
            self.delete("all")
            w, h, r = self.winfo_width(), self.h, self.h // 2
            if w <= h:
                return
            if VEC:   # macOS: round-capped lines, anti-aliased at Retina resolution (see Pic)
                self.create_line(r, h / 2.0, w - r, h / 2.0, width=h, capstyle="round", fill=C["border"])
                if self.v > 0:
                    fw = max(h, int(round(w * self.v / 100.0)))
                    self.create_line(r, h / 2.0, fw - r, h / 2.0, width=h, capstyle="round", fill=C["accent"])
                return
            self.create_rectangle(r, 0, w - r, h, fill=C["border"], width=0)
            self.create_image(0, 0, anchor="nw", image=self._cap("l", C["border"], self.bgc))
            self.create_image(w - r, 0, anchor="nw", image=self._cap("r", C["border"], self.bgc))
            if self.v <= 0:
                return
            fw = max(h, int(round(w * self.v / 100.0)))
            self.create_rectangle(r, 0, fw - r, h, fill=C["accent"], width=0)
            self.create_image(0, 0, anchor="nw", image=self._cap("l", C["accent"], self.bgc))
            self.create_image(fw - r, 0, anchor="nw",
                              image=self._cap("r", C["accent"], self.bgc if fw >= w else C["border"]))

        def __setitem__(self, key, value):
            if key != "value":
                return tk.Canvas.__setitem__(self, key, value)
            self.v = max(0, min(100, value))
            self._draw()

        def __getitem__(self, key):
            return self.v if key == "value" else tk.Canvas.__getitem__(self, key)

    # Window + header setup: root window, white header with the brand mark and the numbered step links
    # Windows: declare DPI awareness before Tk starts (Tk reads the screen dpi for its scaling), so display
    # scaling gives sharp text and a real S instead of a bitmap-stretched window. System-aware (1), not
    # per-monitor: WM_DPICHANGED is not handled.
    if sys.platform == "win32":
        try:
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    root = tk.Tk()
    if sys.platform == "darwin":
        try:   # keep the title bar and native dialogs light when macOS is in dark mode (Tk 8.6.10+)
            root.tk.call("::tk::unsupported::MacWindowStyle", "appearance", root._w, "aqua")
        except tk.TclError:
            pass
    root.title("OLSEDG Helper")
    root.resizable(True, True)
    root.configure(bg=C["canvas"])

    # Scale: Windows display scaling raises Tk's dpi; pixel paddings follow it. macOS works in points already.
    if sys.platform == "darwin":
        S = 1.0
    else:
        try:
            S = max(1.0, round(root.winfo_fpixels("1i") / 96.0 * 4) / 4.0)
        except tk.TclError:
            S = 1.0

    def px(n):
        return int(round(n * S))

    RP = px(3)   # room around a control for its focus ring

    # Fonts: Inter when installed, else the platform UI font (Segoe UI / San Francisco / a Linux sans)
    _fams = set(tkfont.families(root))
    FAM = next((f for f in ("Inter", "Inter Variable") if f in _fams), None)
    if FAM is None:
        if sys.platform == "win32":
            FAM = "Segoe UI" if "Segoe UI" in _fams else None
        elif sys.platform != "darwin":
            FAM = next((f for f in ("Noto Sans", "Liberation Sans", "DejaVu Sans", "Cantarell", "Ubuntu")
                        if f in _fams), None)
    SEMI = next((f for f in ((FAM + " SemiBold", FAM + " Semibold") if FAM else ()) if f in _fams), None)

    def _font(size, weight="normal", underline=False):
        """weight: normal | semi | bold. Semibold uses the family's Semibold face when there is one."""
        if weight == "semi" and SEMI:
            return tkfont.Font(root=root, family=SEMI, size=-px(size), weight="normal", underline=underline)
        w = "normal" if weight == "normal" else "bold"
        if FAM:
            return tkfont.Font(root=root, family=FAM, size=-px(size), weight=w, underline=underline)
        f = tkfont.nametofont("TkDefaultFont").copy()
        f.configure(size=-px(size), weight=w, underline=underline, slant="roman")
        return f

    F = {
        "brand": _font(16, "bold"), "h": _font(17, "semi"), "body": _font(14), "body_b": _font(14, "semi"),
        "label": _font(14, "semi"), "sm": _font(13), "sm_m": _font(12, "semi"), "sm_link": _font(13, underline=True),
        "xs": _font(12), "btn": _font(14, "semi"), "btn_sm": _font(13, "semi"), "nav": _font(14),
        "chip": _font(11, "bold"), "chip_lg": _font(14, "semi"), "tip": _font(11, "bold"),
    }
    root.option_add("*Font", F["body"])
    root.option_add("*TCombobox*Listbox.font", F["body"])
    root.option_add("*TCombobox*Listbox.background", C["surface"])
    root.option_add("*TCombobox*Listbox.foreground", C["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", C["accent_soft2"])
    root.option_add("*TCombobox*Listbox.selectForeground", C["accent_press"])
    root.option_add("*TCombobox*Listbox.borderWidth", px(12))
    root.option_add("*TCombobox*Listbox.relief", "flat")
    root.option_add("*TCombobox*Listbox.selectBorderWidth", 0)
    root.option_add("*TCombobox*Listbox.highlightThickness", 0)
    root.option_add("*TCombobox*Listbox.activeStyle", "none")

    for _seq, _kind in (("<Enter>", "enter"), ("<Leave>", "leave"),
                        ("<ButtonPress-1>", "press"), ("<ButtonRelease-1>", "release")):
        root.bind_class(IX_TAG, _seq, lambda e, k=_kind: _ix_event(e, k))

    W0, H0, WMIN, HMIN = 600, 630, 500, 620   # HMIN: the tallest step state at the minimum width

    # ttk styles: clam honours colours on every platform; the combobox sits borderless inside a Field
    sty = ttk.Style(); sty.theme_use("clam")
    try:
        if VEC:   # macOS: an image element would be 1x on Retina; clam's own arrow is drawn at device resolution
            # (clam insets it by 3px per side: arrowsize 16 draws a 9x5 triangle, the site's chevron size)
            raise tk.TclError("vector arrow")
        _chev = _raster(("chev", px(30)), px(30), px(16), C["surface"],
                        _icon_layers("chevron", px(2), 0, px(16), C["text4"]))
        sty.element_create("Chevron.downarrow", "image", _chev)
        _arrow = "Chevron.downarrow"
    except tk.TclError:
        _arrow = "Combobox.downarrow"
    for _name, _fg in (("Field.TCombobox", C["text"]), ("Placeholder.TCombobox", C["text4"])):
        sty.layout(_name, [("Combobox.field", {"sticky": "nswe", "children": [
            (_arrow, {"side": "right", "sticky": ""}),
            ("Combobox.padding", {"expand": "1", "sticky": "nswe", "children": [
                ("Combobox.textarea", {"sticky": "nswe"})]})]})])
        sty.configure(_name, fieldbackground=C["surface"], background=C["surface"], foreground=_fg,
                      bordercolor=C["surface"], lightcolor=C["surface"], darkcolor=C["surface"],
                      arrowcolor=C["text4"], arrowsize=px(16), selectbackground=C["surface"], selectforeground=_fg,
                      padding=(px(11), px(9), px(4), px(9)), insertwidth=0)
        sty.map(_name, fieldbackground=[("readonly", "focus", C["surface"]), ("readonly", C["surface"])],
                foreground=[("readonly", "focus", _fg), ("readonly", _fg)],
                selectbackground=[("readonly", "focus", C["surface"])],
                selectforeground=[("readonly", "focus", _fg)],
                background=[("active", C["surface"]), ("pressed", C["surface"])],
                bordercolor=[("focus", C["surface"])], lightcolor=[("focus", C["surface"])])
    sty.configure("ComboboxPopdownFrame", background=C["surface"], bordercolor=C["border_strong"],
                  relief="solid", borderwidth=1)
    sty.layout("Thin.Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
        ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
    sty.configure("Thin.Vertical.TScrollbar", troughcolor=C["surface"], background=C["border_strong"],
                  bordercolor=C["surface"], lightcolor=C["border_strong"], darkcolor=C["border_strong"],
                  gripcount=0, arrowsize=px(8), relief="flat", borderwidth=0)
    sty.map("Thin.Vertical.TScrollbar",
            background=[("pressed", C["control"]), ("active", C["border_hover"])],
            lightcolor=[("pressed", C["control"]), ("active", C["border_hover"])],
            darkcolor=[("pressed", C["control"]), ("active", C["border_hover"])])

    # Header bar: brand mark + product name, then the numbered step links (the website's header)
    hdr = tk.Frame(root, bg=C["surface"])
    hdr.pack(fill="x")
    # (the update control's focus ring takes RP around it: the brand row is RP shorter at the top, bottom and right,
    # so the brand mark and the control's border sit where a 30px row with 20px margins puts them)
    brand = tk.Frame(hdr, bg=C["surface"])
    brand.pack(fill="x", padx=(px(20), px(20) - RP), pady=(px(10) - RP, px(4) - RP))
    brand.columnconfigure(2, weight=1)
    brand.rowconfigure(0, minsize=px(30) + 2 * RP)   # the same height with the control on a second row
    _bm = Pic(brand).brand(px(30))
    _bm.grid(row=0, column=0)
    titles = tk.Frame(brand, bg=C["surface"])
    titles.grid(row=0, column=1, sticky="w", padx=(px(10), 0))
    tk.Label(titles, text="OLSEDG Helper", font=F["brand"], bg=C["surface"], fg=C["text"],
             bd=0, padx=0, pady=0).grid(row=0, column=0, sticky="nw")

    def _build_date_text():
        if not BUILD_DATE:
            return "running from source"
        try:
            return "built " + datetime.strptime(BUILD_DATE, "%Y-%m-%d").strftime("%d %b %Y").lstrip("0")
        except ValueError:
            return "built " + BUILD_DATE
    # quiet secondary line under the product name: the brand row's right side stays free for the update control
    tk.Label(titles, text=_build_date_text(), font=F["xs"], bg=C["surface"], fg=C["text4"], bd=0, padx=0,
             pady=0).grid(row=1, column=0, sticky="nw")

    # Update control (top right): checks GitHub, then offers a one-click update
    upd = HeadAction(brand, lambda: on_update_click())
    _upd_row = [None]

    # what the update control can show: (text, style, icon, icon colour, clickable)
    _UPD_STATES = {
        "checking": ("Checking for updates…", "quiet", None, None, False),
        "up_to_date": ("Up to date", "quiet", "check", C["success"], True),
        "update_available": ("Update available — click to update", "action", "up", None, True),
        "source": ("Running from source", "quiet", None, None, False),
        "unknown": ("Couldn't check for updates (click to retry)", "secondary", "refresh", None, True),
        "downloading": ("Downloading update… 100%", "quiet", "download", C["accent"], False),
        "installing": ("Installing… the helper will reopen", "quiet", "progress", C["accent"], False),
    }

    def _upd_widest():
        """The widest the update control gets in this run (a source run only ever shows two states), so the header
        picks its rows once and keeps its height whatever the check returns."""
        keys = ("checking", "source") if not BUILD_COMMIT else _UPD_STATES
        return max(HeadAction.width_for(t, st, ic, ck) for t, st, ic, _c, ck in (_UPD_STATES[k] for k in keys))

    def _hdr_fit(e=None):
        """The update control sits at the right of the brand row; when the brand, the build date and the control's
        widest text do not fit beside each other, it sits on a second header row (nothing is shortened)."""
        try:
            avail = brand.winfo_width()
            if avail <= 1:
                return
            need = (_bm.winfo_reqwidth() + px(10) + titles.winfo_reqwidth() + px(16)
                    + max(upd.winfo_reqwidth(), _upd_widest()))
            row = 0 if need <= avail else 1
            if row != _upd_row[0]:
                _upd_row[0] = row
                if row == 0:
                    upd.grid(row=0, column=3, columnspan=1, sticky="e", pady=0)
                else:
                    upd.grid(row=1, column=0, columnspan=4, sticky="e", pady=(px(2), 0))
        except tk.TclError:
            pass
    upd.grid(row=0, column=3, sticky="e")
    brand.bind("<Configure>", _hdr_fit)
    upd.bind("<Configure>", _hdr_fit, add="+")

    def _upd_show(text, style="quiet", icon=None, icon_color=None, clickable=False):
        upd.show(text, style, icon, icon_color, clickable)
        root.after_idle(_hdr_fit)

    _upd_show("Checking for updates…")
    _update_state = {"status": None, "release": None, "busy": False}

    def _show_update_state(result):
        _update_state.update(status=result["status"], release=result.get("release"))
        text, style, icon, colour, _ck = _UPD_STATES[result["status"]]
        _upd_show(text, style, icon, colour,
                  clickable=not _update_state["busy"] and result["status"] in ("up_to_date", "update_available",
                                                                                "unknown"))

    def check_updates_async():
        _upd_show("Checking for updates…")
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
        _upd_show("Downloading update…", icon="download", icon_color=C["accent"])
        def progress(fraction):
            root.after(0, lambda: _upd_show(f"Downloading update… {fraction * 100:.0f}%",
                                            icon="download", icon_color=C["accent"]))
        def run():
            try:
                extra_env = None
                if kind == "mac":
                    command = prepare_mac_update(target, asset, os.getpid(), progress)
                else:
                    command, extra_env = prepare_windows_update(target, asset, progress)
                root.after(0, lambda: _upd_show("Installing… the helper will reopen",
                                                icon="progress", icon_color=C["accent"]))
                launch_detached(command, extra_env)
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

    navbar = tk.Frame(hdr, bg=C["surface"])
    navbar.pack(fill="x", padx=px(12), pady=(0, px(6)))
    tk.Frame(root, bg=C["border"], height=1).pack(fill="x")

    content = tk.Frame(root, bg=C["canvas"])
    content.pack(fill="both", expand=True, padx=px(16), pady=(px(12), 0))

    tabs, navs, _cur = [], [], [0]

    def select_tab(i):
        """Show step i (0..2): the step links stand in for notebook tabs."""
        _hide_tip()
        changed = i != _cur[0]
        for j, t in enumerate(tabs):
            if j != i:
                t.pack_forget()
        tabs[i].pack(fill="both", expand=True)
        for j, n in enumerate(navs):
            n.set_current(j == i)
        _cur[0] = i
        # keyboard focus left inside a hidden step would let Space/Return fire a control nobody can see
        try:
            f = root.focus_get()
        except (tk.TclError, KeyError):
            f = None
        if f is not None and any(j != i and (str(f) + ".").startswith(str(t) + ".") for j, t in enumerate(tabs)):
            navs[i].focus_set()
        # Re-read the installed models each time Manage Models is opened
        if changed and i == 2:
            refresh_t3()

    def _nav_move(i, d):
        k = (i + d) % len(navs)
        navs[k].focus_set()
        select_tab(k)
        return "break"

    for _i, _label in enumerate(("Ollama Setup", "Install Model", "Manage Models")):
        _n = NavStep(navbar, _i + 1, _label, command=lambda i=_i: select_tab(i))
        _n.pack(side="left", padx=(0, px(2)))
        _n.bind("<Left>", lambda e, i=_i: _nav_move(i, -1))
        _n.bind("<Right>", lambda e, i=_i: _nav_move(i, 1))
        navs.append(_n)

    def _panel(num, title, desc=None, scroll=False):
        """A numbered white panel on the grey canvas: head (step number, title, description) and a body.
        scroll: the body scrolls when its content is taller than the window (box.scroll is its VScroll)."""
        box = RoundBox(content, radius=px(16), fill=C["surface"], border=C["border"], outer=C["canvas"])
        head = tk.Frame(box.body, bg=C["surface"])
        head.pack(fill="x", padx=(px(20), px(20) - RP), pady=(px(12), px(10)))
        Pic(head).tile(None, 30, C["accent_soft"], C["accent"], C["surface"], radius=9,
                       tile_border=C["accent_border"], text=str(num), font=F["chip_lg"]).pack(
            side="left", anchor="n" if desc else "center")
        txt = tk.Frame(head, bg=C["surface"])
        txt.pack(side="left", fill="x", expand=True, padx=(px(12), 0))
        row = tk.Frame(txt, bg=C["surface"])
        row.pack(fill="x")
        ls = F["h"].metrics("linespace")
        tk.Label(row, text=title, font=F["h"], bg=C["surface"], fg=C["text"], bd=0, padx=0,
                 pady=max(0, (px(30) - ls) // 2)).pack(side="left")
        if desc:
            d = tk.Label(txt, text=desc, font=F["sm"], bg=C["surface"], fg=C["text3"], bd=0, padx=0, pady=0,
                         justify="left", anchor="w")
            d.pack(fill="x", pady=(0, px(2)))
            txt.bind("<Configure>", lambda e, d=d: d.configure(wraplength=max(px(100), e.width)))
        tk.Frame(box.body, bg=C["border"], height=1).pack(fill="x")
        if scroll:
            sf = tk.Frame(box.body, bg=C["surface"])
            sf.pack(fill="both", expand=True, padx=px(20) - RP, pady=(0, px(2)))
            box.scroll = VScroll(sf, num - 1)
            body = tk.Frame(box.scroll.inner, bg=C["surface"])
            body.pack(fill="x", pady=(px(14) - RP, px(14) - RP))
        else:
            box.scroll = None
            body = tk.Frame(box.body, bg=C["surface"])
            body.pack(fill="both", expand=True, padx=px(20) - RP, pady=(px(14) - RP, px(16) - RP))
        body.columnconfigure(0, weight=1)
        tabs.append(box)
        return box, head, row, body

    # Tab 1 (Ollama Setup): validate Ollama installation and auto-start if needed
    tab1, _, th, p1 = _panel(1, "Validate Ollama Setup")

    # Title + tooltip (hover or keyboard focus shows it; it is drawn inside the window, so it is never clipped)
    def _tip_img(color, ring):
        s = px(26)
        layers = []
        if ring:
            layers.append((C["accent"], _ring(s / 2.0, s / 2.0, px(12), px(2))))
        layers.append((color, _ring(s / 2.0, s / 2.0, px(8.25), max(1.0, 1.5 * S))))
        return _raster(("tipicon", s, color, ring), s, s, C["surface"], layers)

    if VEC:   # macOS: canvas items stay sharp on Retina (see Pic)
        _ts = px(26)
        tip = tk.Canvas(th, width=_ts, height=_ts, bg=C["surface"], bd=0, highlightthickness=0, cursor="hand2",
                        takefocus=1)
        tip.create_oval(_ts / 2.0 - px(11), _ts / 2.0 - px(11), _ts / 2.0 + px(11), _ts / 2.0 + px(11),
                        outline=C["surface"], width=px(2), tags="focus")
        _tr = px(8.25)
        tip.create_oval(_ts / 2.0 - _tr, _ts / 2.0 - _tr, _ts / 2.0 + _tr, _ts / 2.0 + _tr,
                        outline=C["text4"], width=max(1.0, 1.5 * S), tags="ring")
        tip.create_text(_ts / 2.0, _ts / 2.0, text="?", font=F["tip"], fill=C["text4"], tags="q")
    else:
        tip = tk.Label(th, image=_tip_img(C["text4"], False), text="?", compound="center", font=F["tip"],
                       fg=C["text4"], bg=C["surface"], bd=0, padx=0, pady=0, cursor="hand2", takefocus=1)

    def _tip_paint(color, ring):
        if VEC:
            tip.itemconfigure("focus", outline=C["accent"] if ring else C["surface"])
            tip.itemconfigure("ring", outline=color)
            tip.itemconfigure("q", fill=color)
        else:
            tip.configure(image=_tip_img(color, ring), fg=color)

    tip.pack(side="left", padx=(px(4), 0))

    _tw = [None]
    def _tip_focused():
        try:
            return tip == tip.focus_get()
        except (tk.TclError, KeyError):
            return False
    def _show_tip(e=None):
        if _tw[0]: return
        w = RoundBox(root, radius=px(10), fill=C["tip"], outer=C["surface"], bw=0)
        tk.Label(w.body, text=("Ollama runs open-source LLMs locally on your computer.\n"
                               "OLSEDG Helper sends prompts to it to generate synthetic\n"
                               "responses — no data ever leaves your machine."),
                 bg=C["tip"], fg=C["tip_text"], font=F["sm"], padx=px(12), pady=px(10),
                 justify="left").pack()
        w.update_idletasks()
        rx, ry = root.winfo_rootx(), root.winfo_rooty()
        lo = tab1.winfo_rootx() - rx + px(12)
        hi = tab1.winfo_rootx() - rx + tab1.winfo_width() - px(12)
        x = min(max(tip.winfo_rootx() - rx - px(16), lo), max(lo, hi - w.winfo_reqwidth()))
        y = tip.winfo_rooty() - ry + tip.winfo_height() + px(4)
        w.place(x=x, y=y)
        w.lift()
        _tw[0] = w
        _tip_paint(C["accent"], _tip_focused())
    def _hide_tip(e=None):
        if _tw[0]: _tw[0].destroy(); _tw[0] = None
        focused = _tip_focused()
        _tip_paint(C["accent"] if focused else C["text4"], focused)
    tip.bind("<Enter>", _show_tip); tip.bind("<Leave>", lambda e: None if _tip_focused() else _hide_tip())
    tip.bind("<FocusIn>", _show_tip); tip.bind("<FocusOut>", _hide_tip); tip.bind("<Escape>", _hide_tip)
    def _toggle_tip(e=None):
        _hide_tip() if _tw[0] else _show_tip()
        return "break"
    for _seq in ("<Return>", "<KP_Enter>", "<space>"):
        tip.bind(_seq, _toggle_tip)

    # Status card (title + detail + download link) and the Check Again button
    t1_stat = StatusCard(p1)
    t1_stat.grid(row=0, column=0, sticky="ew", padx=RP, pady=(RP, 0))
    t1_stat.grid_remove()

    t1_btn = Button(p1, "Check Again", lambda: Thread(target=do_check, daemon=True).start(),
                    kind="secondary", icon="refresh")
    t1_btn.grid(row=1, column=0, sticky="w", pady=(px(14) - RP, 0))

    def do_check():
        root.after(0, lambda: t1_stat.set("progress", "Checking…"))
        ok = _ollama_ok()
        if not ok and _ollama_installed():
            root.after(0, lambda: t1_stat.set("progress", "Ollama found — starting…"))
            _start_ollama()
            for _ in range(12):
                time.sleep(1)
                if _ollama_ok(): ok = True; break
        versions = ollama_version_status(wait=True) if ok else {}
        def u():
            if ok:
                refresh_t3()   # Ollama may have just started: list its models now
                if versions.get("update_available"):
                    t1_stat.set("update", "Ollama is running, but an update is available.",
                                f"You have Ollama {versions['installed']}; the latest is {versions['latest']}. "
                                "Newer models need the latest Ollama: use Check for Updates in the Ollama menu, "
                                "or download it.", link="↗  ollama.com/download", url="https://ollama.com/download")
                else:
                    current = (f"Ollama {versions['installed']} is up to date. "
                               if versions.get("installed") and versions.get("latest") else "")
                    t1_stat.set("success", "Ollama is running.",
                                current + "Proceed to Install Model to choose your LLM.")
            elif _ollama_installed():
                t1_stat.set("error", "Could not start Ollama.",
                            "Try opening Ollama manually, then click Check Again.")
            else:
                t1_stat.set("error", "Ollama not installed.",
                            "Download and install Ollama, then click Check Again. If you use another engine (Splash, "
                            "Atomic Chat, LM Studio …), you don't need Ollama: keep this window open and choose your "
                            "engine on the website.",
                            link="↗  ollama.ai — download Ollama", url="https://ollama.ai")
        root.after(0, u)

    # Tab 2 (Install Model): model picker, download progress bar, and ollama pull integration
    tab2, _, _, p2 = _panel(2, "Install a Model", "Choose a model for generating synthetic survey responses.",
                            scroll=True)
    t2_scroll = tab2.scroll

    def _field_label(parent, text, row):
        tk.Label(parent, text=text, font=F["label"], fg=C["text2"], bg=C["surface"], bd=0, padx=0,
                 pady=0).grid(row=row, column=0, sticky="w", padx=RP, pady=(RP, px(6) - RP))

    _field_label(p2, "Model", 0)
    t2_var = tk.StringVar(value="Select a model")
    t2_fld = Field(p2)
    t2_fld.grid(row=1, column=0, sticky="ew")
    t2_cb  = ttk.Combobox(t2_fld.inner, textvariable=t2_var, values=MODEL_LIST,
                           state="readonly", font=F["body"], style="Placeholder.TCombobox", takefocus=1)
    t2_cb.pack(fill="x", padx=RP + 1, pady=RP + 1)
    t2_fld.attach(t2_cb, "hand2")
    try:   # the drop-down list's scrollbar matches the model list's thin one (ttk's own popdown widget)
        _pd = t2_cb.tk.call("ttk::combobox::PopdownWindow", str(t2_cb))
        t2_cb.tk.call(f"{_pd}.f.sb", "configure", "-style", "Thin.Vertical.TScrollbar")
        t2_cb.tk.call(f"{_pd}.f.l", "configure", "-activestyle", "none", "-borderwidth", px(12),
                      "-relief", "flat", "-selectborderwidth", 0, "-highlightthickness", 0,
                      "-background", C["surface"], "-foreground", C["text"],
                      "-selectbackground", C["accent_soft2"], "-selectforeground", C["accent_press"])
        # hover row: the item under the pointer is highlighted, as the arrow keys already do
        t2_cb.tk.call("bind", f"{_pd}.f.l", "<Motion>",
                      "%W selection clear 0 end; %W selection set [%W nearest %y]; %W activate [%W nearest %y]")
    except tk.TclError:
        pass
    t2_var.trace_add("write", lambda *a: t2_cb.configure(
        style="Placeholder.TCombobox" if t2_var.get() in ("Select a model", "") else "Field.TCombobox"))

    # "Other" entry (shown only when Other is selected)
    t2_of = tk.Frame(p2, bg=C["surface"])
    t2_of.columnconfigure(0, weight=1)
    t2_of.grid(row=2, column=0, sticky="ew", pady=(px(12) - RP, 0))
    t2_of.grid_remove()
    t2_ov = tk.StringVar()
    _field_label(t2_of, "Model name", 0)
    t2_ofld = Field(t2_of)
    t2_ofld.grid(row=1, column=0, sticky="ew")
    _els = F["body"].metrics("linespace")
    t2_oe = tk.Entry(t2_ofld.inner, textvariable=t2_ov, font=F["body"], bg=C["surface"], fg=C["text"],
                     insertbackground=C["text"], selectbackground=C["accent_soft2"], selectforeground=C["text"],
                     relief="flat", bd=0, highlightthickness=0, disabledbackground=C["surface2"])
    _ep = px(40) + 2 * RP - _els
    t2_oe.pack(fill="x", padx=(RP + 1 + px(11), RP + 1 + px(6)), pady=(_ep // 2, _ep - _ep // 2))
    t2_ofld.attach(t2_oe, "xterm")
    tk.Label(t2_of, text="Names from ollama.com/library (e.g. llama3.2:1b) run most reliably.\n"
                         "Hugging Face models (hf.co/…) may not work with every Ollama version.",
             font=F["sm"], fg=C["text3"], bg=C["surface"], bd=0, padx=0, pady=0,
             justify="left").grid(row=2, column=0, sticky="w", padx=RP, pady=(px(6) - RP, 0))

    # Info badge (size + installed status)
    t2_badge = Badge(p2)
    t2_badge.grid(row=3, column=0, sticky="w", padx=RP, pady=(px(10) - RP, 0))
    t2_badge.grid_remove()

    # Progress frame
    t2_pf = tk.Frame(p2, bg=C["surface"])
    t2_pf.columnconfigure(0, weight=1)
    t2_pf.grid(row=4, column=0, sticky="ew", padx=RP, pady=(px(14) - RP, 0))
    t2_pf.grid_remove()
    t2_pg = Progress(t2_pf)
    t2_pg.grid(row=0, column=0, sticky="ew")
    t2_pl = AutoLabel(t2_pf, text="", font=F["sm"], fg=C["text2"], bg=C["surface"], bd=0, padx=0, pady=0,
                      anchor="w")
    t2_pl.grid(row=1, column=0, sticky="ew", pady=(px(8), 0))
    t2_pl.grid_remove()

    t2_stat = StatusCard(p2)
    t2_stat.grid(row=5, column=0, sticky="ew", padx=RP, pady=(px(12) - RP, 0))
    t2_stat.grid_remove()

    # names that work, offered after a failed Hugging Face download (one row each, then a "more versions" note)
    t2_sug = tk.Frame(p2, bg=C["surface"])
    t2_sug.columnconfigure(0, weight=1)
    t2_sug.grid(row=6, column=0, sticky="ew", pady=(px(8) - RP, 0))
    t2_sug.grid_remove()

    t2_btn = Button(p2, "Install Model", lambda: None, kind="primary", icon="download",
                    widths=("Install Model", "Installing…", "Reinstall"))
    t2_btn.grid(row=7, column=0, sticky="w", pady=(px(14) - RP, 0))

    def _clear_suggestions():
        for w in t2_sug.winfo_children(): w.destroy()
        t2_sug.grid_remove()

    def _use_suggested(name):
        try:   # used from the keyboard: the row goes away, so keep focus on the next step (Install Model)
            f = root.focus_get()
        except (tk.TclError, KeyError):
            f = None
        refocus = f is not None and (str(f) + ".").startswith(str(t2_sug) + ".")
        t2_var.set("Other Model")
        t2_of.grid()
        t2_ov.set(name)
        _clear_suggestions()
        t2_stat.set("note", f"{name} filled in. Click Install Model.")
        if refocus:
            t2_btn.focus_set()

    def _show_suggestions(suggestions):
        _clear_suggestions()
        suggestions = suggestions or []
        group = []   # one layout for the whole list
        for i, (name, size) in enumerate(suggestions[:6]):
            Choice(t2_sug, name, size or "", lambda n=name: _use_suggested(n), group).grid(row=i, column=0,
                                                                                            sticky="ew")
        if len(suggestions) > 6:
            tk.Label(t2_sug, text=f"…and {len(suggestions) - 6} more versions on the model's Hugging Face page.",
                     font=F["sm"], fg=C["text3"], bg=C["surface"], bd=0, padx=0, pady=0, justify="left",
                     anchor="w").grid(row=6, column=0, sticky="w", padx=RP, pady=(px(6) - RP, 0))
        if suggestions:
            t2_sug.grid()

    # keyboard focus in the step scrolls the focused control into view
    def _t2_focus(e):
        if isinstance(e.widget, tk.Misc) and t2_scroll.contains(e.widget) and _cur[0] == 1:
            t2_scroll.reveal(e.widget)
    root.bind_all("<FocusIn>", _t2_focus, add="+")
    for _seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        root.bind_all(_seq, t2_scroll.wheel, add="+")
        # the wheel over the closed model picker scrolls the step instead of silently changing the chosen model
        t2_cb.bind(_seq, lambda e: (t2_scroll.wheel(e), "break")[1])

    def _check_installed_async(model_name, callback):
        def run():
            names = [m.get("name", "") for m in _installed_models()]
            callback(any(model_name_matches(model_name, n) for n in names))
        Thread(target=run, daemon=True).start()

    _install_busy = [False]   # a download is running: its progress stays visible whatever else is selected

    def _selected_model():
        val = t2_var.get()
        return t2_ov.get().strip() if val == "Other Model" else val

    def on_t2_select(e=None):
        val = t2_var.get()
        if not _install_busy[0]:
            t2_pf.grid_remove()
        t2_stat.clear()
        t2_badge.grid_remove()
        if val == "Other Model":
            t2_of.grid()
            return
        t2_of.grid_remove()
        if val in ("Select a model", ""):
            return
        sz = MODEL_SIZES.get(val, "")
        t2_badge.set("neutral", f"Download size: {sz}" if sz else "Size: checking…"); t2_badge.grid()
        def on_installed(already):
            def u():
                if already:
                    t2_badge.set("success", "Already installed" + (f"  ·  {sz}" if sz else ""), icon="check")
                    t2_badge.grid()
                    t2_stat.set("success",
                                f"{val} is ready. You can now generate synthetic responses on SEDG.",
                                link="↗  Open SEDG at synthstudy.vercel.app", url="https://synthstudy.vercel.app")
                    if not _install_busy[0]:
                        t2_btn.config(text="Reinstall")
                else:
                    if sz:
                        t2_badge.set("neutral", f"Download size: {sz}"); t2_badge.grid()
                    else:
                        t2_badge.grid_remove()
                    t2_stat.clear()
                    if not _install_busy[0]:
                        t2_btn.config(text="Install Model")
            root.after(0, u)
        _check_installed_async(val, on_installed)

    t2_cb.bind("<<ComboboxSelected>>", on_t2_select)

    def _open_install(model):
        """Website button: bring the window to the front at Install Model with this model chosen."""
        busy = _install_busy[0]
        def u():
            root.deiconify(); root.lift()
            root.attributes("-topmost", True)
            root.after(400, lambda: root.attributes("-topmost", False))
            root.focus_force()
            select_tab(1)
            if busy:
                return
            t2_var.set(model if model in MODEL_SIZES else "Other Model")
            if model not in MODEL_SIZES:
                t2_ov.set(model)
            on_t2_select()
            if model not in MODEL_SIZES:
                t2_stat.set("note", f"{model} filled in. Click Install Model.")
        root.after(0, u)
        return {"success": not busy, **({"reason": "busy"} if busy else {})}

    _OPEN_INSTALL["handler"] = _open_install

    def do_install():
        val   = t2_var.get()
        model = (t2_ov.get().strip() if val == "Other Model"
                 else (None if val in ("Select a model", "") else val))
        if not model:
            t2_stat.set("error", "Please select or enter a model name."); return

        _install_busy[0] = True
        t2_btn.config(state="busy", text="Installing…")
        _clear_suggestions()
        t2_stat.clear()
        t2_pf.grid()
        t2_pg["value"] = 0; t2_pl.config(text=f"Installing {model}")

        def say(text):   # always names the model being installed: another one may be selected meanwhile
            t2_pl.config(text=f"Installing {model}  ·  {text}" if text else f"Installing {model}")

        def on_p(status, total, completed):
            def u():
                if total and completed:
                    t2_pg["value"] = int(completed / total * 100)
                    say(f"{status}  ·  {completed/1024**2:.0f} / {total/1024**2:.0f} MB")
                else:
                    say(status)
            root.after(0, u)

        def on_done():
            def u():
                t2_pg["value"] = 100; t2_pl.config(text="")
                t2_stat.set("success", f"{model} is ready to use.",
                            link="↗  Open SEDG at synthstudy.vercel.app", url="https://synthstudy.vercel.app")
                _install_busy[0] = False; t2_btn.config(state="normal", text="Install Model")
                if _selected_model() == model:
                    t2_badge.set("success", "Installed", icon="check"); t2_badge.grid()
                else:   # another model is selected: its own size label stays
                    t2_pf.grid_remove()
                refresh_t3()   # show the new model in Manage Models
            root.after(0, u)

        def on_err(msg, suggestions=None):
            def u():
                t2_stat.set("error", "Error:" if _selected_model() == model else f"{model} was not installed:", msg)
                _show_suggestions(suggestions)
                t2_pf.grid_remove()
                _install_busy[0] = False; t2_btn.config(state="normal", text="Install Model")
                t2_scroll.reveal(t2_stat, t2_btn)   # the message (and the names to pick) in view
            root.after(0, u)

        def short(msg):
            """A raw request error (a 280-character ConnectionError) is cut to three lines; the full text goes to
            the log. The helper's own messages are shown whole."""
            if len(msg) <= 160:
                return msg
            print(f"Error: {msg}", file=sys.stderr)
            return msg[:157].rstrip() + "…"

        def run():
            # Ensure Ollama is running before pulling
            root.after(0, lambda: say("Checking Ollama…"))
            if not _ensure_ollama_running():
                on_err("Ollama is not running. Validate setup in tab 1 first."); return
            root.after(0, lambda: say("Connecting to Ollama…"))
            try:
                resp = requests.post(f"{OLLAMA_BASE}/api/pull",
                                     json={"name": model}, stream=True, timeout=None)
                for line in resp.iter_lines():
                    if line:
                        d = json.loads(line)
                        # Ollama reports a failed download (e.g. a misspelled name) as an
                        # "error" line inside an HTTP 200 reply, so check every line
                        if d.get("error"):
                            root.after(0, lambda: say("Checking which versions are available…"))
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
                on_err(short(str(ex)))

        Thread(target=run, daemon=True).start()

    t2_btn.config(command=do_install)

    # Tab 3 (Manage Models): scrollable list of installed models with per-model uninstall
    tab3, _, t3h, p3 = _panel(3, "Installed Models")
    p3.rowconfigure(1, weight=1)

    t3_ref = Button(t3h.master.master, "Refresh", lambda: refresh_t3(), kind="secondary", size="sm",
                    icon="refresh")
    t3_ref.pack(side="right", anchor="center", before=t3h.master)

    # Scrollable model list (the scrollbar only appears when the list overflows)
    t3_canvas_frame = tk.Frame(p3, bg=C["surface"])
    t3_canvas_frame.grid(row=1, column=0, sticky="nsew", padx=RP, pady=(RP, 0))
    t3_canvas = tk.Canvas(t3_canvas_frame, bg=C["surface"], highlightthickness=0, bd=0,
                          yscrollincrement=px(20))
    t3_vsb = ttk.Scrollbar(t3_canvas_frame, orient="vertical", command=t3_canvas.yview,
                           style="Thin.Vertical.TScrollbar")
    t3_canvas.configure(yscrollcommand=t3_vsb.set)
    t3_canvas.pack(side="left", fill="both", expand=True)
    t3_list = tk.Frame(t3_canvas, bg=C["surface"])
    t3_list_id = t3_canvas.create_window((0, 0), window=t3_list, anchor="nw")
    _t3_over = [False]

    def _t3_sync():
        h = t3_list.winfo_reqheight()
        t3_canvas.configure(scrollregion=(0, 0, t3_canvas.winfo_width(), h))
        over = h > t3_canvas.winfo_height() > 1
        if over != _t3_over[0]:
            _t3_over[0] = over
            if over:
                t3_vsb.pack(side="right", fill="y", padx=(px(8), 0), before=t3_canvas)
            else:
                t3_vsb.pack_forget()
        if not over:
            t3_canvas.yview_moveto(0)

    def _t3_on_resize(e):
        t3_canvas.itemconfig(t3_list_id, width=e.width)
        _t3_sync()
    t3_canvas.bind("<Configure>", _t3_on_resize)

    def _t3_on_frame_resize(e):
        _t3_sync()
    t3_list.bind("<Configure>", _t3_on_frame_resize)

    # Mouse wheel scroll (see _wheel_steps), over the list only
    _t3_acc = [0]
    def _t3_scroll(e):
        if _cur[0] != 2 or not _t3_over[0]:
            return
        try:
            w = root.winfo_containing(e.x_root, e.y_root)
        except (tk.TclError, KeyError):
            return
        if w is None or not (str(w) + ".").startswith(str(t3_canvas_frame) + "."):
            return
        n = _wheel_steps(e, _t3_acc)
        if n:
            t3_canvas.yview_scroll(n, "units")
        return "break"
    for _seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        t3_canvas.bind_all(_seq, _t3_scroll, add="+")

    t3_stat = StatusCard(p3)
    t3_stat.grid(row=0, column=0, sticky="ew", padx=RP, pady=(RP, px(12) - RP))
    t3_stat.grid_remove()

    def _t3_fit(lbl, name, width, btn):
        """Truncate a long model name with an ellipsis so it never pushes the Uninstall button out."""
        f = F["body_b"]
        try:
            # a queued <Configure> can fire after refresh_t3() destroyed the row
            if not (lbl.winfo_exists() and btn.winfo_exists()):
                return
            avail = width - px(12 + 32 + 12 + 10 + 12) + RP - btn.winfo_reqwidth()
            if f.measure(name) <= avail:
                lbl.configure(text=name); return
            lo, hi = 0, len(name)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if f.measure(name[:mid] + "…") <= avail: lo = mid
                else: hi = mid - 1
            lbl.configure(text=name[:lo] + "…")
        except tk.TclError:
            return

    def _t3_reveal(row):
        """Keyboard focus on a row's Uninstall button scrolls the whole row into view."""
        def go():
            try:
                if not (_t3_over[0] and row.winfo_exists()):
                    return
                H = t3_list.winfo_reqheight()
                if H <= 0:
                    return
                top = row.winfo_rooty() - t3_list.winfo_rooty()
                bot = top + row.winfo_height()
                a, b = t3_canvas.yview()
                if top < a * H:
                    t3_canvas.yview_moveto(top / H)
                elif bot > b * H:
                    t3_canvas.yview_moveto((bot - t3_canvas.winfo_height()) / H)
            except tk.TclError:
                pass
        root.after_idle(go)

    def _t3_message(text):
        """Empty list state: a centred icon tile and the message."""
        box = tk.Frame(t3_list, bg=C["surface"])
        box.pack(fill="x", pady=(px(28), px(12)))
        Pic(box).tile("box", 44, C["surface3"], C["text3"], C["surface"], radius=12, icon=22,
                      tile_border=C["border"]).pack()
        tk.Label(box, text=text, font=F["body_b"], fg=C["text2"], bg=C["surface"], bd=0,
                 pady=0).pack(pady=(px(12), 0))

    def refresh_t3():
        for w in t3_list.winfo_children(): w.destroy()
        t3_stat.clear()
        tk.Label(t3_list, text="Loading…", fg=C["text3"], bg=C["surface"],
                 font=F["sm"], bd=0, padx=0).pack(anchor="w", pady=(px(2), 0))

        def do():
            models = sorted(_installed_models(), key=lambda m: m.get("name", "").lower())
            def upd():
                for w in t3_list.winfo_children(): w.destroy()
                if not models:
                    _t3_message("No models installed.")
                    return
                for m in models:
                    name = m.get("name", "")
                    sz   = m.get("size", 0)
                    row  = RoundBox(t3_list, radius=px(10), fill=C["surface"], border=C["border"])
                    row.pack(fill="x", pady=(0, px(8)))
                    rb = row.body
                    rb.columnconfigure(1, weight=1)
                    Pic(rb).tile("box", 32, C["accent_soft"], C["accent"], C["surface"], radius=8,
                                 icon=17).grid(row=0, column=0, rowspan=2, padx=(px(12), px(12)), pady=px(12))
                    nl = tk.Label(rb, text=name, font=F["body_b"], bg=C["surface"], fg=C["text"],
                                  bd=0, padx=0, pady=0, anchor="w")
                    if sz:
                        nl.grid(row=0, column=1, sticky="sew")
                        tk.Label(rb, text=f"{sz/1024**3:.1f} GB",
                                 font=F["sm"], fg=C["text3"], bd=0, padx=0, pady=0, anchor="w",
                                 bg=C["surface"]).grid(row=1, column=1, sticky="new", pady=(px(1), 0))
                    else:
                        nl.grid(row=0, column=1, rowspan=2, sticky="ew")

                    def make_rm(n):
                        def rm():
                            if not messagebox.askyesno(
                                    "Uninstall", f"Remove {n}?\nThis frees up disk space.", parent=root):
                                return
                            def do_rm():
                                try:
                                    r = requests.delete(f"{OLLAMA_BASE}/api/delete",
                                                        json={"name": n}, timeout=10)
                                    def af():
                                        # refresh first: refresh_t3() clears the message, which must stay visible
                                        refresh_t3()
                                        if r.ok:
                                            t3_stat.set("success", f"{n} removed.")
                                        else:
                                            t3_stat.set("error", f"Failed to remove {n}.")
                                    root.after(0, af)
                                except Exception as ex:
                                    root.after(0, lambda m=str(ex): t3_stat.set("error", m))
                            Thread(target=do_rm, daemon=True).start()
                        return rm

                    rmb = Button(rb, "Uninstall", make_rm(name), kind="danger", size="sm")
                    rmb.grid(row=0, column=2, rowspan=2, padx=(px(10), px(12) - RP))
                    rb.bind("<Configure>", lambda e, l=nl, n=name, b=rmb: _t3_fit(l, n, e.width, b))
                    rmb.bind("<FocusIn>", lambda e, r=row: _t3_reveal(r), add="+")
            root.after(0, upd)
        Thread(target=do, daemon=True).start()

    t3_ref.config(command=refresh_t3)

    # Footer: copyright label at the bottom of the window
    ftr = tk.Frame(root, bg=C["canvas"])
    ftr.pack(fill="x", side="bottom", before=content)
    ftr_lbl = tk.Label(ftr,
             text="© 2026 Siva Shanmugam Mariappan and Ashwin Malshe. Licensed under the MIT License.",
             font=F["xs"], fg=C["text4"], bg=C["canvas"], bd=0, justify="center")
    ftr_lbl.pack(pady=(px(8), px(10)))
    def _ftr_wrap(e):
        # one line when it fits, else two balanced lines (no lone last word)
        avail, need = max(px(200), e.width - px(32)), F["xs"].measure(ftr_lbl.cget("text"))
        ftr_lbl.configure(wraplength=avail if need <= avail else min(avail, need // 2 + px(70)))
    ftr.bind("<Configure>", _ftr_wrap)

    select_tab(0)

    # Title bar / taskbar icon: the brand mark with transparent corners instead of Tk's feather (macOS uses the
    # bundle's icon for the Dock, and iconphoto there would replace it)
    def _brand_icon(size):
        inside = _rrect(0, 0, size, size, 9 * size / 32.0)
        layers = [(C["accent"], inside)] + [(c, _shape_fn(sh)) for c, sh in _brand_shapes(size)]
        img = _raster(("brand_icon", size), size, size, C["accent"], layers)
        for y in range(size):
            for x in range(size):
                if not inside(x + 0.5, y + 0.5):
                    img.transparency_set(x, y, True)
        return img
    if sys.platform != "darwin":
        try:
            root.iconphoto(True, _brand_icon(px(32)), _brand_icon(px(16)))
        except tk.TclError:
            pass

    # Window size from the screen: 150% / 200% Windows scaling on a 1080p / 1440p laptop leaves ~1000 px of work area.
    # winfo_screenheight is the whole screen, so leave room for the taskbar / menu bar and the title bar.
    try:
        root.update_idletasks()
        _sw, _sh = root.winfo_screenwidth(), root.winfo_screenheight()
        _avail = _sh - px(110)
        if sys.platform == "win32":
            try:   # the real work area (screen minus taskbar), less the title bar and frame
                import ctypes
                from ctypes import wintypes
                _wa = wintypes.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(_wa), 0):
                    _wah = _wa.bottom - _wa.top
                    if 0 < _wah <= _sh:
                        _avail = max(_avail, _wah - px(48))
            except Exception:
                pass
        _need = max(root.winfo_reqheight(), px(HMIN))
        _h = min(max(px(H0), _need), _avail)
        _x = max(0, (_sw - px(W0)) // 2)
        root.geometry(f"{px(W0)}x{_h}+{_x}+{max(0, (_sh - _h - px(80)) // 2)}")
        root.minsize(px(WMIN), min(_need, _avail))
    except tk.TclError:
        root.geometry(f"{px(W0)}x{px(H0)}")
        root.minsize(px(WMIN), px(HMIN))

    # Startup + window close handler: trigger initial Ollama check and wire WM_DELETE_WINDOW
    Thread(target=do_check, daemon=True).start()
    root.after(800, refresh_t3)
    root.after(1500, check_updates_async)
    root.after(300, confirm_update_started)
    if os.environ.pop("SEDG_UPDATE_FAILED", ""):   # the update script put this version back
        root.after(2500, lambda: _manual_update("The new version did not start, so your previous version was "
                                                "put back. Nothing was lost."))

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
