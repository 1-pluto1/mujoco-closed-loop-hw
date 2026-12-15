"""Zero-dependency OpenAI-compatible VLM client (DeepSeek / OpenAI / Qwen-VL / Gemini)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw


def stitch_views(global_rgb: np.ndarray, wrist_rgb: np.ndarray, camera_mode: str = "both") -> Image.Image:
    """Create a labeled dual-camera (or global-only) image for VLM visual inspection."""
    im_g = Image.fromarray(global_rgb).convert("RGB")
    if camera_mode == "global_only":
        w, h = im_g.size
        canvas = Image.new("RGB", (w, h + 28), (24, 24, 28))
        canvas.paste(im_g, (0, 28))
        ImageDraw.Draw(canvas).text((8, 6), "Global View (Third-Person)", fill=(240, 240, 240))
        return canvas

    im_w = Image.fromarray(wrist_rgb).convert("RGB")
    if im_w.size != im_g.size:
        im_w = im_w.resize(im_g.size)
    w, h = im_g.size
    canvas = Image.new("RGB", (w * 2, h + 28), (24, 24, 28))
    canvas.paste(im_g, (0, 28))
    canvas.paste(im_w, (w, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), "Global View (agentview)", fill=(240, 240, 240))
    draw.text((w + 8, 6), "Wrist View (eye_in_hand)", fill=(130, 235, 165))
    return canvas


def image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


@dataclass
class VLMConfig:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    camera_mode: str = "both"  # "both" | "global_only"
    timeout_sec: int = 60

    @classmethod
    def from_env(cls, camera_mode: str = "both") -> "VLMConfig":
        key = (
            os.environ.get("VLM_API_KEY")
            or os.environ.get("DEEPSEEK_LOW_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        base_url = os.environ.get("VLM_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
        model = os.environ.get("VLM_MODEL") or "deepseek-flash"
        return cls(api_key=key, base_url=base_url.rstrip("/"), model=model, camera_mode=camera_mode)


class VLMClient:
    """Calls an OpenAI-compatible Vision-Language Model for task planning and state verification."""

    def __init__(self, config: VLMConfig):
        if not config.api_key:
            raise RuntimeError(
                "Missing VLM API key. Export DEEPSEEK_LOW_API_KEY (or VLM_API_KEY / OPENAI_API_KEY)."
            )
        self.config = config
        self.call_count = 0

    def _chat_json(self, system_prompt: str, user_text: str, image: Image.Image) -> Dict[str, Any]:
        url = f"{self.config.base_url}/v1/chat/completions"
        payload = {
            "model": self.config.model,
            "temperature": 0.1,
            "max_tokens": 2048,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
                    ],
                },
            ],
        }
        last_err: Optional[Exception] = None
        for _ in range(2):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.config.api_key}",
                },
                method="POST",
            )
            self.call_count += 1
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                msg = body["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                if not content and msg.get("reasoning_content"):
                    content = str(msg["reasoning_content"])
                return _extract_json(content)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"VLM HTTP {e.code}: {err_body}") from e
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Failed to parse VLM JSON response after retries: {last_err}")

    def decompose_task(
        self,
        instruction: str,
        global_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        candidate_objects: List[str],
    ) -> Dict[str, Any]:
        """Decompose a full language instruction into target object, container, distractors, and steps."""
        img = stitch_views(global_rgb, wrist_rgb, self.config.camera_mode)
        sys_prompt = (
            "You are a robotic manipulation planner inspecting MuJoCo tabletop camera images. "
            "Always reply with a single valid JSON object and no extra prose."
        )
        user_text = (
            f"Task instruction: \"{instruction}\"\n"
            f"Detected scene body names: {candidate_objects}\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "target_object": "<exact body name from list to pick up>",\n'
            '  "goal_container": "<exact body name from list to place into>",\n'
            '  "distractors": ["<other body names to avoid>"],\n'
            '  "steps": ["step 1 ...", "step 2 ...", "step 3 ..."]\n'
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
    ) -> Dict[str, Any]:
        """Inspect latest camera views after an action and decide whether to proceed or recover."""
        img = stitch_views(global_rgb, wrist_rgb, self.config.camera_mode)
        sys_prompt = (
            "You are a strict closed-loop visual inspector for a tabletop robot arm. "
            "Carefully examine BOTH the global view and the wrist view (if shown) to verify "
            "whether the gripper actually holds the target object or whether the grasp missed/slipped. "
            "Always reply with a single valid JSON object."
        )
        if stage == "after_grasp":
            criteria = (
                f"We just attempted to grasp '{target_name}' and lifted the arm (attempt #{attempt}). "
                "Check carefully: is the target object clearly lifted in the air between the gripper fingers, "
                "or is the gripper empty / holding the wrong object while the target is still on the table?"
            )
            statuses = "GRASPED | MISSED_GRASP | WRONG_OBJECT | MISALIGNED"
        else:
            criteria = (
                f"We just attempted to place '{target_name}' into '{goal_name}' (attempt #{attempt}). "
                "Check carefully: is the target object now inside the goal container, or did it drop outside?"
            )
            statuses = "PLACED_SUCCESS | DROPPED_OUTSIDE | STILL_HOLDING"

        user_text = (
            f"Task: \"{instruction}\"\n"
            f"Stage: {stage}\n"
            f"{criteria}\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "observation": "<concise description of what you see in global and wrist views>",\n'
            f'  "status": "{statuses}",\n'
            '  "needs_recovery": true or false,\n'
            '  "recovery_action": "NONE | OPEN_LIFT_REALIGN_RETRY | RELEASE_AND_RETRY",\n'
            '  "reason": "<brief justification>"\n'
            "}"
        )
        return self._chat_json(sys_prompt, user_text, img)
