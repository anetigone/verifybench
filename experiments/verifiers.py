"""RGB-only inputs for local baselines, OpenRouter and OpenAI Platform."""

import base64
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen


@dataclass(frozen=True)
class Observation:
    task: str
    instruction: str
    frames: tuple[tuple[str, Path], ...]


@dataclass(frozen=True)
class Assessment:
    score: float
    preferred_probe: str
    raw: str | None = None
    served_model: str | None = None
    served_provider: str | None = None
    usage: dict | None = None


class CenterVerifier:
    """Diagnostic for the fixed 320 px camera. Prefer a side view if the target is hidden."""

    def assess(self, observation):
        from PIL import Image

        _, path = observation.frames[-1]
        with Image.open(path) as image:
            width = image.width
            xs = [i % width for i, (r, g, b) in enumerate(image.convert("RGB").getdata())
                  if g > 70 and g > 1.45 * r and g > 1.45 * b]
        probe = "wait" if xs else "side"
        centered = bool(xs) and abs(sum(xs) / len(xs) - (width - 1) / 2) < 15
        return Assessment(float(centered), probe)


class HeuristicVerifier:
    """Controlled-scene color/position heuristic to exercise the full pipeline."""

    def assess(self, observation):
        from PIL import Image

        name, path = observation.frames[-1]
        with Image.open(path) as image:
            image = image.convert("RGB")
            width = image.width
            green = []
            reference = []
            is_box = observation.task == "place_close"
            for index, (r, g, b) in enumerate(image.getdata()):
                point = (index % width, index // width)
                if g > 70 and g > 1.45 * r and g > 1.45 * b:
                    green.append(point)
                if is_box and r > 1.35 * g and g > 1.25 * b and r > 65:
                    reference.append(point)
                if not is_box and b > 1.45 * g and b > 1.45 * r and b > 60:
                    reference.append(point)

        probe = "side" if is_box else "wait"
        if not green or not reference:
            return Assessment(0.5, probe)
        gx = sum(p[0] for p in green) / len(green)
        gy = sum(p[1] for p in green) / len(green)
        left = min(p[0] for p in reference)
        right = max(p[0] for p in reference)
        top = min(p[1] for p in reference)
        bottom = max(p[1] for p in reference)
        if is_box:
            overlap = left < gx < right and top < gy < bottom
            return Assessment((0.93 if overlap else 0.07) if name == "side" else (0.5 if overlap else 0.07), probe)
        aligned = abs(gx - (left + right) / 2) < 0.32 * (right - left) and gy < top
        return Assessment(0.92 if aligned else (0.08 if name == "wait" else 0.5), probe)


def _setting(variable):
    key = os.environ.get(variable)
    if key:
        return key.strip()
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == variable:
                return value.strip().strip("\"'")
    return None


class _ChatVerifier:
    prompt_version = "fields-v2"

    def __init__(self, model):
        self.key = _setting(self.key_variable)
        if not self.key:
            raise ValueError(f"Set {self.key_variable} in the environment or project .env file.")
        self.model = model

    def assess(self, observation):
        looked_again = observation.frames[-1][0] in {"side", "wait"}
        options = (
            "You already received the additional observation. Assess the postcondition with the available evidence."
            if looked_again else
            "If you had one more observation, select side for a different view now or wait for a later front view."
        )
        content = [{"type": "text", "text": (
            f"Verify this tabletop robot subtask: {observation.instruction}\n"
            "Estimate the probability that the release satisfies the stated stable precondition. "
            "An occluded target may still be present. Use only the supplied images. "
            f"{options}\n"
            'Return only a JSON object with two keys. "success_probability" must be a number '
            'from 0 to 1 and "preferred_probe" must be either "side" or "wait".'
        )}]
        captions = {"before": "Before release", "post": "Front view immediately after release",
                    "side": "Side view immediately after release", "wait": "Front view 0.7 seconds later"}
        for name, path in observation.frames:
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.extend([
                {"type": "text", "text": captions[name]},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            ])
        payload = {"model": self.model, "messages": [{"role": "user", "content": content}],
                   "temperature": 0, **self.options()}
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        try:
            with self.send(request) as response:
                result = json.load(response)
        except HTTPError as exc:
            try:
                error = json.load(exc)["error"]
                code = error.get("code") or error.get("type")
            except (ValueError, KeyError, TypeError, AttributeError):
                code = None
            detail = str(code).replace(self.key, "[redacted]")[:80] if code else "unknown"
            raise RuntimeError(f"{self.service} returned HTTP {exc.code}: {detail}") from None
        except URLError as exc:
            raise RuntimeError(f"{self.service} connection failed: {type(exc.reason).__name__}") from None
        try:
            raw = result["choices"][0]["message"]["content"]
            if self.service == "OpenAI":
                result["provider"] = "OpenAI"
            return _parse(raw, result)
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{self.service} returned no valid verifier answer: {exc}") from exc


class OpenRouterVerifier(_ChatVerifier):
    key_variable = "OPENROUTER_API_KEY"
    endpoint = "https://openrouter.ai/api/v1/chat/completions"
    service = "OpenRouter"

    def __init__(self, model, provider=None):
        super().__init__(model)
        self.provider = provider

    def options(self):
        options = {"max_tokens": 1024}
        if self.provider:
            options["provider"] = {"only": [self.provider], "allow_fallbacks": False}
        return options

    def send(self, request):
        return urlopen(request, timeout=90)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class OpenAIVerifier(_ChatVerifier):
    key_variable = "OPENAI_API_KEY"
    endpoint = "https://api.openai.com/v1/chat/completions"
    service = "OpenAI"

    def __init__(self, model):
        super().__init__(model)
        proxy = _setting("OPENAI_PROXY")
        # ProxyHandler() honors HTTPS_PROXY and Windows Internet Settings.
        handler = ProxyHandler({"https": proxy}) if proxy else ProxyHandler()
        self.opener = build_opener(handler, _NoRedirect())

    def options(self):
        options = {"max_completion_tokens": 1024, "store": False}
        if self.model.startswith("gpt-5.4-"):
            options["reasoning_effort"] = "none"
        return options

    def send(self, request):
        return self.opener.open(request, timeout=90)


def _parse(raw, metadata):
    if not isinstance(raw, str):
        raise ValueError("missing text output")
    content = raw.strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[-1][:-3].strip()
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError("verifier answer must be a JSON object")
    score = value["success_probability"]
    probe = value["preferred_probe"]
    if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1 or probe not in ("side", "wait"):
        raise ValueError("expected a probability in [0,1] and a side or wait probe")
    return Assessment(float(score), probe, raw, metadata.get("model"), metadata.get("provider"), metadata.get("usage"))
