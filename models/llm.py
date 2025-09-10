import os
from typing import List, Dict, Any
from loguru import logger

# Optional imports - guard if not installed
try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None

try:
    import openai
except Exception:
    openai = None

try:
    import google.generativeai as genai
except Exception:
    genai = None

# Helper: normalize messages (langchain_core style SystemMessage/HumanMessage/AIMessage-like dicts)


def _messages_to_simple(messages: List[Any]) -> List[Dict[str, str]]:
    """
    Accepts message objects (SystemMessage/HumanMessage/AIMessage or dicts) and
    returns a list of dicts: {role: 'system'|'user'|'assistant', content: str}
    """
    simple = []
    for m in messages:
        # Accept dict form
        if isinstance(m, dict):
            role = m.get("role", "user")
            content = m.get("content", "")
            simple.append({"role": role, "content": content})
            continue

        # Langchain-core message objects usually have .type or .__class__.__name__
        content = getattr(m, "content", None) or getattr(
            m, "text", None) or str(m)
        name = getattr(m, "type", None) or m.__class__.__name__.lower()
        if "system" in name:
            role = "system"
        elif "human" in name:
            role = "user"
        elif "ai" in name or "assistant" in name:
            role = "assistant"
        else:
            role = "user"
        simple.append({"role": role, "content": content})
    return simple

# --------- Groq Adapter ----------


class GroqWrapper:
    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant"):
        if ChatGroq is None:
            raise RuntimeError(
                "langchain_groq.ChatGroq not available (install langchain_groq).")
        if not api_key:
            raise ValueError("GROQ_API_KEY not provided")
        self.client = ChatGroq(api_key=api_key, model=model)
        self.model = model

    def invoke(self, messages: List[Any]) -> Any:
        # Convert messages into expected shape for ChatGroq (looks for role/text)
        simple = _messages_to_simple(messages)
        # Many langchain/wrapper clients accept list of dicts with 'role' and 'content'
        resp = self.client.invoke(simple)
        # Some wrappers return an object with .content; some plain string. Normalize:
        if hasattr(resp, "content"):
            return resp
        # otherwise return a simple object with .content

        class R:
            pass
        r = R()
        r.content = str(resp)
        return r


def get_chatgroq_model():
    """Initialize and return the Groq chat model (wrapper with .invoke(messages))."""
    try:
        api_key = os.getenv("GROQ_API_KEY", "")
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        groq_model = GroqWrapper(api_key=api_key, model=model)
        return groq_model
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Groq model: {str(e)}")

# --------- OpenAI Adapter ----------


class OpenAIWrapper:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", temperature: float = 0.2):
        if openai is None:
            raise RuntimeError("openai package not installed.")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not provided")
        openai.api_key = api_key
        self.model = model
        self.temperature = temperature

    def invoke(self, messages: List[Any]):
        simple = _messages_to_simple(messages)
        # Convert to OpenAI chat format
        o_messages = [{"role": m["role"], "content": m["content"]}
                    for m in simple]
        resp = openai.ChatCompletion.create(
            model=self.model,
            messages=o_messages,
            temperature=self.temperature,
        )
        text = resp.choices[0].message.get("content") if resp.choices else ""

        class R:
            pass
        r = R()
        r.content = text
        return r


def get_chatopenai_model():
    api_key = os.getenv("OPENAI_API_KEY", "")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    temp = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
    return OpenAIWrapper(api_key=api_key, model=model, temperature=temp)

# --------- Gemini Adapter ----------


class GeminiWrapper:
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        if genai is None:
            raise RuntimeError("google.generativeai package not installed.")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not provided")
        genai.configure(api_key=api_key)
        self.model = model

    def invoke(self, messages: List[Any]):
        simple = _messages_to_simple(messages)
        # Map to Gemini messages (a list of dicts with 'role' and 'content' often works)
        resp = genai.generate_text(model=self.model, messages=simple)
        # genai responses can vary; try to extract text
        text = ""
        try:
            if isinstance(resp, dict):
                text = resp.get("candidates", [{}])[0].get("content", "")
            else:
                text = getattr(resp, "text", str(resp))
        except Exception:
            text = str(resp)

        class R:
            pass
        r = R()
        r.content = text
        return r


def get_chatgemini_model():
    api_key = os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    return GeminiWrapper(api_key=api_key, model=model)

# --------- Selector ----------


def get_preferred_model(preferred: str | None = None):
    """
    preferred: 'openai' | 'groq' | 'gemini' or None (auto-select)
    Auto select priority: OPENAI -> GROQ -> GEMINI (if keys available).
    Returns an object with .invoke(messages) method.
    """
    preferred = (preferred or os.getenv("PREFERRED_PROVIDER") or "").lower()
    try:
        if preferred == "openai":
            return get_chatopenai_model()
        if preferred == "groq":
            return get_chatgroq_model()
        if preferred == "gemini":
            return get_chatgemini_model()
    except Exception as e:
        logger.warning(f"Preferred model init failed: {e}")

    # Auto detection
    if os.getenv("OPENAI_API_KEY"):
        try:
            return get_chatopenai_model()
        except Exception as e:
            logger.warning(f"OpenAI init failed: {e}")
    if os.getenv("GROQ_API_KEY"):
        try:
            return get_chatgroq_model()
        except Exception as e:
            logger.warning(f"Groq init failed: {e}")
    if os.getenv("GEMINI_API_KEY"):
        try:
            return get_chatgemini_model()
        except Exception as e:
            logger.warning(f"Gemini init failed: {e}")

    raise RuntimeError(
        "No valid provider API key found. Set OPENAI_API_KEY or GROQ_API_KEY or GEMINI_API_KEY.")
