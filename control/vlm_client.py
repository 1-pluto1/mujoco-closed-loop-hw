"""Zero-dependency OpenAI-compatible VLM client for pure visual grounding & closed-loop inspection."""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import random
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from control.vision_estimator import draw_coordinate_grid


def _cap_image_dim(img: Image.Image, max_dim: int) -> Image.Image:
    if max_dim > 0 and max(img.size) > max_dim:
        w0, h0 = img.size
        ratio = float(max_dim) / float(max(w0, h0))
        return img.resize((max(64, int(round(w0 * ratio))), max(64, int(round(h0 * ratio)))), Image.Resampling.BILINEAR)
    return img


def stitch_views(
    global_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    camera_mode: str = "both",
    with_grid: bool = False,
    max_dim: int = 512,
) -> Image.Image:
    """Create a labeled dual-camera (or global-only) image for VLM visual inspection."""
    if with_grid:
        im_g = draw_coordinate_grid(global_rgb, max_dim=max_dim)
    else:
        im_g = _cap_image_dim(Image.fromarray(global_rgb).convert("RGB"), max_dim=max_dim)
    if camera_mode == "global_only":
        w, h = im_g.size
        canvas = Image.new("RGB", (w, h + 28), (24, 24, 28))
        canvas.paste(im_g, (0, 28))
        title = "Global View (0-100 Grid)" if with_grid else "Global View (Third-Person)"
        ImageDraw.Draw(canvas).text((8, 6), title, fill=(240, 240, 240))
        return canvas

    im_w = Image.fromarray(wrist_rgb).convert("RGB")
    if im_w.size != im_g.size:
        im_w = im_w.resize(im_g.size, Image.Resampling.BILINEAR)
    w, h = im_g.size
    canvas = Image.new("RGB", (w * 2, h + 28), (24, 24, 28))
    canvas.paste(im_g, (0, 28))
    canvas.paste(im_w, (w, 28))
    draw = ImageDraw.Draw(canvas)
    title_g = "Global View (0-100 Grid)" if with_grid else "Global View (agentview)"
    draw.text((8, 6), title_g, fill=(240, 240, 240))
    draw.text((w + 8, 6), "Wrist View (eye_in_hand)", fill=(130, 235, 165))
    return canvas


def image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])
    return json.loads(text)


_PLACEHOLDER_KEY_MARKERS = (
    "your-api-key",
    "your_api_key",
    "sk-your-",
    "placeholder",
    "replace-me",
    "replace_me",
    "changeme",
    "example-key",
    "example_key",
    "dummy-key",
    "dummy_key",
    "put-your",
    "insert-your",
)


def is_placeholder_api_key(key: str) -> bool:
    """Return True if an API key is an unedited template placeholder."""
    val = (key or "").strip()
    if not val:
        return False
    low = val.lower()
    if (low.startswith("<") and low.endswith(">")) or low in ("xxx", "xxxx", "none", "null"):
        return True
    return any(marker in low for marker in _PLACEHOLDER_KEY_MARKERS)


def _is_canonical_origin(
    url: str,
    expected_host: str,
    allowed_paths: Tuple[str, ...] = ("", "/", "/v1", "/v1/"),
) -> bool:
    """Return True iff URL is exact HTTPS default-port origin with no userinfo/query/fragment or extra slashes."""
    raw = (url or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False
    try:
        parsed = urllib.parse.urlsplit(raw)
    except Exception:
        return False
    if (parsed.scheme or "").lower() != "https":
        return False
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        return False
    if (parsed.hostname or "").lower() != expected_host:
        return False
    if parsed.port not in (None, 443):
        return False
    if parsed.query or parsed.fragment or "?" in raw or "#" in raw:
        return False
    return parsed.path in allowed_paths


def _is_canonical_deepseek_url(url: str) -> bool:
    return _is_canonical_origin(url, "api.deepseek.com")


def _is_canonical_openai_url(url: str) -> bool:
    return _is_canonical_origin(url, "api.openai.com")


@dataclass
class VLMConfig:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    camera_mode: str = "both"  # "both" | "global_only"
    timeout_sec: int = 60
    max_image_dim: int = 512
    use_json_mode: bool = False

    @classmethod
    def from_env(cls, camera_mode: str = "both") -> "VLMConfig":
        def _env(name: str) -> str:
            return (os.environ.get(name) or "").strip()

        def _real_key(val: str) -> str:
            return val if (val and not is_placeholder_api_key(val)) else ""

        vlm_key_raw = _env("VLM_API_KEY")
        vlm_base = _env("VLM_BASE_URL")
        ds_key_raw = _env("DEEPSEEK_LOW_API_KEY") or _env("DEEPSEEK_API_KEY")
        ds_base = _env("DEEPSEEK_BASE_URL")
        openai_key_raw = _env("OPENAI_API_KEY")
        openai_base = _env("OPENAI_BASE_URL")
        model_override = _env("VLM_MODEL")

        vlm_key = _real_key(vlm_key_raw)
        ds_key = _real_key(ds_key_raw)
        openai_key = _real_key(openai_key_raw)

        # Bind provider-specific credentials strictly to exact canonical HTTPS origins so
        # an unrelated provider key (e.g. OPENAI_API_KEY) is NEVER sent to DeepSeek,
        # arbitrary subdomains, non-HTTPS/nonstandard-port URLs, or custom gateways.
        if vlm_base:
            base_url = vlm_base
            is_canon_ds = _is_canonical_deepseek_url(vlm_base)
            is_canon_oa = _is_canonical_openai_url(vlm_base)
            if vlm_key:
                key = vlm_key
            elif is_canon_ds and ds_key:
                key = ds_key
            elif is_canon_oa and openai_key:
                key = openai_key
            elif vlm_key_raw:
                key = vlm_key_raw
            elif is_canon_ds and ds_key_raw:
                key = ds_key_raw
            elif is_canon_oa and openai_key_raw:
                key = openai_key_raw
            else:
                key = ""
            default_model = "gpt-4o-mini" if is_canon_oa else "deepseek-flash"
            model = model_override or (_env("OPENAI_MODEL") if is_canon_oa else "") or default_model
        elif vlm_key:
            key = vlm_key
            base_url = ds_base or "https://api.deepseek.com"
            model = model_override or "deepseek-flash"
        elif ds_key:
            base_url = ds_base or "https://api.deepseek.com"
            key = ds_key if _is_canonical_deepseek_url(base_url) else ""
            model = model_override or "deepseek-flash"
        elif ds_base:
            # Explicit DEEPSEEK_BASE_URL without a real DeepSeek/VLM key: refuse to borrow OPENAI_API_KEY.
            key = vlm_key_raw or (ds_key_raw if _is_canonical_deepseek_url(ds_base) else "")
            base_url = ds_base
            model = model_override or "deepseek-flash"
        elif openai_key:
            base_url = openai_base or "https://api.openai.com/v1"
            key = openai_key if _is_canonical_openai_url(base_url) else ""
            model = model_override or _env("OPENAI_MODEL") or "gpt-4o-mini"
        elif vlm_key_raw or ds_key_raw:
            # Preserve placeholder key so setup_env.sh and VLMClient emit a clear PLACEHOLDER diagnostic.
            key = vlm_key_raw or ds_key_raw
            base_url = "https://api.deepseek.com"
            model = model_override or "deepseek-flash"
        elif openai_key_raw:
            base_url = openai_base or "https://api.openai.com/v1"
            key = openai_key_raw if _is_canonical_openai_url(base_url) else ""
            model = model_override or _env("OPENAI_MODEL") or "gpt-4o-mini"
        else:
            key = ""
            base_url = openai_base or "https://api.deepseek.com"
            model = model_override or "deepseek-flash"

        json_mode = _env("VLM_JSON_MODE").lower() in ("1", "true", "yes")
        return cls(
            api_key=key,
            base_url=base_url.rstrip("/"),
            model=model,
            camera_mode=camera_mode,
            use_json_mode=json_mode,
        )


class _PostHeaderStreamError(RuntimeError):
    """Non-retryable transport error after response headers were already received."""


class VLMClient:
    """Calls an OpenAI-compatible VLM for pure visual grounding and closed-loop state verification."""

    def __init__(self, config: VLMConfig):
        if not config.api_key:
            raise RuntimeError(
                f"Missing VLM API key for endpoint '{config.base_url}'. "
                "Export DEEPSEEK_LOW_API_KEY (for DeepSeek), OPENAI_API_KEY (for OpenAI), "
                "or VLM_API_KEY (required when using a custom VLM_BASE_URL)."
            )
        if is_placeholder_api_key(config.api_key):
            raise RuntimeError(
                "Placeholder VLM API key detected (e.g. 'sk-your-api-key-here'). "
                "Edit .env and configure a real API key before running."
            )
        self.config = config
        self.call_count = 0
        self.call_stats: list[Dict[str, Any]] = []
        self._conn: Optional[http.client.HTTPConnection] = None
        parsed_base = urllib.parse.urlsplit(self.config.base_url)
        self._scheme = parsed_base.scheme or "https"
        self._host = parsed_base.hostname or ""
        self._port = parsed_base.port or (443 if self._scheme == "https" else 80)
        base_path = parsed_base.path.rstrip("/")
        if base_path.endswith("/chat/completions"):
            joined_path = base_path
        elif base_path.endswith("/v1"):
            joined_path = f"{base_path}/chat/completions"
        else:
            joined_path = f"{base_path}/v1/chat/completions"
        self._path = f"{joined_path}?{parsed_base.query}" if parsed_base.query else joined_path
        self._full_url = urllib.parse.urlunsplit((self._scheme, parsed_base.netloc, joined_path, parsed_base.query, ""))
        self._ssl_ctx = ssl.create_default_context() if self._scheme == "https" else None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _should_use_proxy(self) -> bool:
        proxies = urllib.request.getproxies()
        if not proxies or self._scheme not in proxies:
            return False
        if self._host and urllib.request.proxy_bypass(self._host):
            return False
        return True

    def _get_connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._host,
                    self._port,
                    timeout=self.config.timeout_sec,
                    context=self._ssl_ctx,
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self._host,
                    self._port,
                    timeout=self.config.timeout_sec,
                )
        return self._conn

    def _post_json(self, body_bytes: bytes) -> Tuple[int, str]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
            "Connection": "keep-alive",
        }
        if self._should_use_proxy():
            self.call_count += 1
            req = urllib.request.Request(self._full_url, data=body_bytes, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                    return int(resp.status), resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                return int(e.code), e.read().decode("utf-8", errors="replace")

        # Attempt persistent keep-alive first; transparently reconnect ONLY when a reused idle socket broke BEFORE headers arrived.
        reused = self._conn is not None
        got_headers = False
        conn = self._get_connection()
        try:
            self.call_count += 1
            conn.request("POST", self._path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            got_headers = True
            raw = resp.read().decode("utf-8", errors="replace")
            status = int(resp.status)
            if resp.will_close:
                self.close()
            return status, raw
        except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError) as exc:
            self.close()
            if got_headers:
                raise _PostHeaderStreamError(f"Connection reset after response headers: {exc}") from exc
            if not reused:
                raise
            conn = self._get_connection()
            try:
                self.call_count += 1
                conn.request("POST", self._path, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                got_headers = True
                raw = resp.read().decode("utf-8", errors="replace")
                status = int(resp.status)
                if resp.will_close:
                    self.close()
                return status, raw
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError) as exc2:
                self.close()
                if got_headers:
                    raise _PostHeaderStreamError(f"Connection reset after response headers: {exc2}") from exc2
                raise
            except Exception:
                self.close()
                raise
        except (http.client.HTTPException, OSError) as exc:
            self.close()
            if got_headers:
                raise _PostHeaderStreamError(f"HTTP error after response headers: {exc}") from exc
            raise

    def reset_stats(self) -> None:
        self.call_stats.clear()

    def get_stats_summary(self) -> Dict[str, Any]:
        if not self.call_stats:
            return {
                "vlm_calls": 0,
                "vlm_time_sec": 0.0,
                "vlm_latency_mean_s": 0.0,
                "vlm_latency_p50_s": 0.0,
                "vlm_latency_p95_s": 0.0,
                "vlm_latency_max_s": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "image_upload_kb": 0.0,
            }
        lats = sorted(s["latency_s"] for s in self.call_stats)
        n = len(lats)
        p50 = lats[n // 2]
        p95 = lats[min(n - 1, int(0.95 * (n - 1)))]
        return {
            "vlm_calls": n,
            "vlm_time_sec": round(sum(lats), 3),
            "vlm_latency_mean_s": round(sum(lats) / n, 3),
            "vlm_latency_p50_s": round(p50, 3),
            "vlm_latency_p95_s": round(p95, 3),
            "vlm_latency_max_s": round(lats[-1], 3),
            "prompt_tokens": sum(s["prompt_tokens"] for s in self.call_stats),
            "completion_tokens": sum(s["completion_tokens"] for s in self.call_stats),
            "cached_tokens": sum(s["cached_tokens"] for s in self.call_stats),
            "reasoning_tokens": sum(s["reasoning_tokens"] for s in self.call_stats),
            "total_tokens": sum(s["total_tokens"] for s in self.call_stats),
            "image_upload_kb": round(sum(s["image_kb"] for s in self.call_stats), 2),
        }

    def _chat_json(self, system_prompt: str, user_text: str, image: Image.Image) -> Dict[str, Any]:
        data_url = image_to_data_url(image)
        image_kb = len(data_url.encode("ascii")) / 1024.0
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "temperature": 0.1,
            "max_tokens": 4096,
            "reasoning_effort": "low",
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }
        if self.config.use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        body_bytes = json.dumps(payload).encode("utf-8")

        last_err: Optional[Exception] = None
        for retry_idx in range(5):
            t_req = time.time()
            try:
                status, raw_body = self._post_json(body_bytes)
                lat_s = time.time() - t_req
                if status >= 400:
                    err_snippet = raw_body[:400]
                    if status in (429, 500, 502, 503, 504) and retry_idx < 4:
                        last_err = RuntimeError(f"VLM HTTP {status}: {err_snippet}")
                        backoff = min(15.0, 1.5 * (1.7 ** retry_idx) + random.uniform(0.15, 0.75))
                        time.sleep(backoff)
                        continue
                    raise RuntimeError(f"VLM HTTP {status}: {err_snippet}")

                body = json.loads(raw_body)
                usage = body.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                t_tok = int(usage.get("total_tokens", p_tok + c_tok))
                cached = int(
                    usage.get("prompt_cache_hit_tokens", 0)
                    or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                )
                reason_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))

                msg = body["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                if not content and msg.get("reasoning_content"):
                    content = str(msg["reasoning_content"])
                parsed = _extract_json(content)
                self.call_stats.append({
                    "latency_s": round(lat_s, 3),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "cached_tokens": cached,
                    "reasoning_tokens": reason_tok,
                    "total_tokens": t_tok,
                    "image_kb": round(image_kb, 2),
                })
                return parsed
            except _PostHeaderStreamError:
                raise
            except RuntimeError as e:
                if "VLM HTTP 4" in str(e) and "VLM HTTP 429" not in str(e):
                    raise
                last_err = e
                if retry_idx < 4:
                    backoff = min(15.0, 1.5 * (1.7 ** retry_idx) + random.uniform(0.15, 0.75))
                    time.sleep(backoff)
            except Exception as e:
                last_err = e
                if retry_idx < 4:
                    backoff = min(15.0, 1.5 * (1.7 ** retry_idx) + random.uniform(0.15, 0.75))
                    time.sleep(backoff)
        raise RuntimeError(f"Failed to parse VLM JSON response after retries: {last_err}")

    def ground_scene(
        self,
        instruction: str,
        global_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        feedback: str = "",
    ) -> Dict[str, Any]:
        """Visually locate target object and goal container on the standalone 0..100 gridded Global View."""
        # Always send standalone Global View for coordinate reading so X=0..100 is unambiguous (never halved).
        img = stitch_views(
            global_rgb,
            wrist_rgb,
            camera_mode="global_only",
            with_grid=True,
            max_dim=self.config.max_image_dim,
        )
        sys_prompt = (
            "You are a precise robotic vision-language planner inspecting a single tabletop camera image "
            "overlaid with a 0..100 yellow coordinate grid (X=0 left to X=100 right, Y=0 top to Y=100 bottom). "
            "Read X and Y directly from the yellow grid numbers printed along the top and left borders. "
            "Always reply with a single valid JSON object and no extra prose."
        )
        feedback_block = (
            f"\nPrevious attempt feedback (correct coordinates carefully): {feedback.strip()}\n"
            if feedback and feedback.strip()
            else ""
        )
        user_text = (
            f'Task instruction: "{instruction}"\n'
            f"{feedback_block}"
            "Using ONLY the gridded Global View (0..100 on X and Y axes):\n"
            "1. Locate the exact visual center of the target object to pick up.\n"
            "2. Locate the exact visual center of the goal container/basket to place it into.\n"
            "3. Break the task into >=3 clear steps.\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "target_name": "<short visual description of target object>",\n'
            '  "target_xy_norm": [x_0_to_100, y_0_to_100],\n'
            '  "goal_name": "<short visual description of goal container>",\n'
            '  "goal_xy_norm": [x_0_to_100, y_0_to_100],\n'
            '  "steps": ["step 1 ...", "step 2 ...", "step 3 ..."]\n'
            "}"
        )
        return self._chat_json(sys_prompt, user_text, img)

    def wrist_align(
        self,
        instruction: str,
        target_name: str,
        wrist_rgb: np.ndarray,
    ) -> Dict[str, Any]:
        """Inspect standalone gridded Wrist View with center crosshair for fine XY visual servoing."""
        img = draw_coordinate_grid(wrist_rgb, step=10, scale=2, max_dim=self.config.max_image_dim)
        w, h = img.size
        draw = ImageDraw.Draw(img)
        cx, cy = w // 2, h // 2
        draw.line([(cx - 18, cy), (cx + 18, cy)], fill=(60, 255, 110), width=2)
        draw.line([(cx, cy - 18), (cx, cy + 18)], fill=(60, 255, 110), width=2)
        draw.ellipse([(cx - 5, cy - 5), (cx + 5, cy + 5)], outline=(60, 255, 110), width=2)

        sys_prompt = (
            "You are a precision wrist-camera visual servoing controller. "
            "The image is a top-down close-up from the robot's wrist camera with a 0..100 coordinate grid "
            "and a green crosshair at the gripper center (50, 50). "
            "Always reply with a single valid JSON object."
        )
        user_text = (
            f'Task: "{instruction}"\n'
            f'Target object: "{target_name}"\n'
            "Locate the center of the target object on this wrist image (0..100 grid, where (50, 50) is the green crosshair).\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "visible": true or false,\n'
            '  "target_wrist_xy_norm": [x_0_to_100, y_0_to_100],\n'
            '  "aligned": true or false,\n'
            '  "reason": "<brief note on offset from green crosshair>"\n'
            "}"
        )
        return self._chat_json(sys_prompt, user_text, img)

    def verify_state(
        self,
        instruction: str,
        stage: str,
        global_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        target_name: str,
        goal_name: str,
        attempt: int,
        gripper_width: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Inspect latest clean Global + Wrist views (no redundant grid) and diagnose action outcome."""
        img = stitch_views(
            global_rgb,
            wrist_rgb,
            self.config.camera_mode,
            with_grid=False,
            max_dim=self.config.max_image_dim,
        )
        sys_prompt = (
            "You are a strict closed-loop visual inspector for a tabletop robot arm. "
            "Examine the provided camera view(s) carefully and report whether the action succeeded or needs recovery. "
            "Always reply with a single valid JSON object and no extra prose."
        )
        proprio_line = ""
        if gripper_width is not None and stage == "after_grasp":
            if gripper_width < 0.008:
                proprio_line = (
                    f"Robot proprioception: gripper finger opening = {gripper_width:.4f} m "
                    "(nearly fully closed — verify closely whether fingers closed on empty air).\n"
                )
            else:
                proprio_line = (
                    f"Robot proprioception: gripper finger opening = {gripper_width:.4f} m "
                    "(partially open — verify visually that the correct target object is held).\n"
                )

        if stage == "after_grasp":
            criteria = (
                f'We just attempted to grasp "{target_name}" and lifted the arm (attempt #{attempt}). '
                "Check carefully: is the target object clearly lifted in the air between the gripper fingers, "
                "or is the gripper empty / holding the wrong object while the target is still on the table?"
            )
            statuses = "GRASPED | MISSED_GRASP | WRONG_OBJECT | MISALIGNED"
        else:
            criteria = (
                f'We just attempted to place "{target_name}" into "{goal_name}" (attempt #{attempt}). '
                "Check carefully: is the target object now inside the goal container, or did it drop outside / remain held?"
            )
            statuses = "PLACED_SUCCESS | DROPPED_OUTSIDE | STILL_HOLDING"

        user_text = (
            f'Task: "{instruction}"\n'
            f"Stage: {stage}\n"
            f"{proprio_line}"
            f"{criteria}\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "observation": "<concise description of visible camera views>",\n'
            f'  "status": "{statuses}",\n'
            '  "needs_recovery": true or false,\n'
            '  "recovery_action": "NONE | OPEN_LIFT_REALIGN_RETRY | REGRASP_AND_REPLACE",\n'
            '  "reason": "<brief justification>"\n'
            "}"
        )
        return self._chat_json(sys_prompt, user_text, img)
