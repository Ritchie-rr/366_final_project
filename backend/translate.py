"""Turn recognised signs (ASL order) into one English sentence with the Claude API.

Only words are sent, never video. If there is no key or the call fails, the signs are
simply joined, so the demo keeps working.
"""
import json
import os

import anthropic
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
MODEL = os.environ.get("ASL_TRANSLATE_MODEL", "claude-opus-5-5")

SYSTEM = """You rewrite a sequence of ASL signs as one natural English sentence.

A sign recogniser produced the signs. Each position has a list of candidates, best first, with
the recogniser's confidence. A position with one candidate was confirmed by the signer.

- Choose exactly one candidate per position, in the signed order, and report them in words_used.
  Keep the first candidate unless it makes no sense in context and another clearly does.
- Express only what was signed. Change word order, add function words (a, the, to, is), and
  inflect words. Do not add people, places, reasons, feelings or details that were not signed.
- Time signs set the tense. With no time sign, use the present tense.
- If the subject was not signed, use "I" only where English needs a subject.
- If the signs do not form a clear sentence, stay close to them rather than inventing a meaning.

Example: TOMORROW FAMILY VISIT -> "My family is visiting tomorrow."
Example: FATHER DRIVE CAR -> "Father drives the car." """

SCHEMA = {
    "type": "object",
    "properties": {
        "words_used": {"type": "array", "items": {"type": "string"}},
        "english": {"type": "string"},
    },
    "required": ["words_used", "english"],
    "additionalProperties": False,
}


def plain(signs, note):
    words = [s[0]["word"] for s in signs]
    return {"english": " ".join(words).capitalize() + ".", "words_used": words,
            "source": "plain", "note": note}


def translate(signs, client=None):
    """signs: one list of {"word", "confidence"} per position, best first."""
    if client is None and not os.environ.get("ANTHROPIC_API_KEY"):
        return plain(signs, "No API key set, so the words are only joined.")
    lines = [f"{i}. " + ", ".join(f"{c['word']} ({c['confidence']:.0%})" for c in cands)
             for i, cands in enumerate(signs, 1)]
    request = dict(
        model=MODEL, max_tokens=4000, system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": "\n".join(lines)}],
    )
    if not MODEL.startswith("claude-haiku"):        # Haiku has no server-side fallback
        request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    try:
        client = client or anthropic.Anthropic(timeout=30.0, max_retries=1)
        resp = client.beta.messages.create(**request)
        if resp.stop_reason != "end_turn":
            return plain(signs, f"Translator stopped early ({resp.stop_reason}).")
        out = json.loads(next(b.text for b in resp.content if b.type == "text"))
        words, english = out["words_used"], out["english"].strip()
    except anthropic.AuthenticationError:
        return plain(signs, "The API key was rejected.")
    except anthropic.RateLimitError:
        return plain(signs, "Rate limit reached, try again shortly.")
    except anthropic.APIStatusError as e:
        print("translate:", e.status_code, e.message)
        return plain(signs, f"Translator error ({e.status_code}).")
    except anthropic.APIConnectionError:
        return plain(signs, "Could not reach the translator.")
    except (ValueError, KeyError, StopIteration):
        return plain(signs, "Unreadable translator reply.")

    # Reject a reply that used a word the recogniser never offered
    ok = len(words) == len(signs) and all(
        w.lower() in {c["word"] for c in cands} for w, cands in zip(words, signs))
    if not ok or not english:
        return plain(signs, "The translator strayed from the signed words, so its answer was dropped.")
    return {"english": english, "words_used": [w.lower() for w in words], "source": "claude", "note": ""}
