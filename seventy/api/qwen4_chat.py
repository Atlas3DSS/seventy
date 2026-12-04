"""The Qwen4 chat encoding: messages and tools as token ids the way Qwen4 models were trained, without a Jinja template.

A port of the chat encoder of the Qwen4 checkpoints (encoding_qwen4.py of Qwen/Qwen4-35B-A3B, Apache-2.0, Copyright
the Qwen team). The conversation becomes a list of segments; a segment of the protocol (roles, think tags, tool-call
tags) is tokenized with its control tokens, and a segment of data (message text, reasoning, tool arguments, tool
schemas) is tokenized as plain text, so that text in a message never becomes a control token. The ids are the
concatenation of the segments' ids.

Differences from Qwen3.x templates that the encoder makes: the reasoning effort is a first system message
("Reasoning effort is set to high."), each earlier assistant turn holds one tight think block before its content
(<think>reasoning</think>content), tool results are tool turns without <tool_response> wrappers, and the generation
prompt ends with <think> (and </think> when thinking is off).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

from .prefix_tokens import encode_text

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"
EFFORTS = ("xhigh", "high", "low", "off")
OPENAI_EFFORTS = {"minimal": "low", "medium": "high", "none": "off"}
"""OpenAI reasoning_effort values that Qwen4 does not have, and the level they map to."""
THINKING = {
    (None, None): "high", (None, "off"): "off", (None, "low"): "low", (None, "high"): "high",
    (None, "xhigh"): "xhigh", (False, None): "off", (False, "off"): "off", (True, None): "high",
    (True, "low"): "low", (True, "high"): "high", (True, "xhigh"): "xhigh",
}
"""(enable_thinking, reasoning_effort) -> the effective reasoning effort; a pair that is not here conflicts."""
ROLES = ("system", "user", "assistant", "tool")


TEXT_TAGS = (THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C)
"""Control tokens that a reply shows as text (the reply parser finds reasoning and tool calls by them)."""


@dataclass
class Segment:
    text: str
    special: bool


def is_qwen4_folder(path: str | Path) -> bool:
    """Whether a checkpoint folder holds the Qwen4 chat encoding (its encoding_qwen4.py)."""
    return (Path(path) / "encoding_qwen4.py").is_file()


def tokenizer_path(path: str | Path) -> Path:
    """The tokenizer.json of a checkpoint folder: in the folder, or in its tokenizer-compat folder (Qwen4 keeps the
    Hugging Face tokenizer there, next to its own tiktoken tokenizer)."""
    path = Path(path)
    compat = path / "tokenizer-compat" / "tokenizer.json"
    return compat if not (path / "tokenizer.json").is_file() and compat.is_file() else path / "tokenizer.json"


def decoding_tokenizer(tokenizer_file: str | Path):
    """The tokenizer of a Qwen4 checkpoint for decoding replies: TEXT_TAGS are special tokens in Qwen4's tokenizer
    (decoding without special tokens would drop them), here plain added tokens as in Qwen3.x tokenizers."""
    from tokenizers import Tokenizer

    raw = json.loads(Path(tokenizer_file).read_text())
    for token in raw.get("added_tokens", []):
        if token.get("content") in TEXT_TAGS:
            token["special"] = False
    return Tokenizer.from_str(json.dumps(raw))


def effort(enable_thinking=None, reasoning_effort=None) -> str:
    """The effective reasoning effort of a request's chat options."""
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError(f"enable_thinking must be true, false or null, not {enable_thinking!r}")
    if isinstance(reasoning_effort, str):
        reasoning_effort = OPENAI_EFFORTS.get(reasoning_effort, reasoning_effort)
    if reasoning_effort is not None and reasoning_effort not in EFFORTS:
        raise ValueError(f"reasoning_effort {reasoning_effort!r} is not supported by this model; it takes "
                         f"{', '.join(EFFORTS)}")
    value = THINKING.get((enable_thinking, reasoning_effort))
    if value is None:
        raise ValueError(f"enable_thinking {enable_thinking} conflicts with reasoning_effort {reasoning_effort!r}")
    return value


def _as_text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _reasoning_text(reasoning) -> str:
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, list):
        out = []
        for part in reasoning:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text"):
                out.append(part.get("text", ""))
            else:
                out.append(_as_text(part))
        return "".join(out)
    return _as_text(reasoning)


def _arguments(arguments) -> list[tuple[str, object]]:
    """Tool-call arguments as ordered (name, value) pairs, from JSON text, a mapping or a list of mappings."""
    if arguments is None:
        return []
    if isinstance(arguments, str):
        s = arguments.strip()
        if not s:
            return []
        try:
            arguments = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"tool arguments are not valid JSON: {arguments!r}") from e
    if isinstance(arguments, dict):
        return list(arguments.items())
    if isinstance(arguments, list):
        pairs = []
        for item in arguments:
            if not isinstance(item, dict):
                raise ValueError(f"a list of tool arguments must hold objects, not {item!r}")
            pairs.extend(item.items())
        return pairs
    raise ValueError(f"tool arguments of type {type(arguments).__name__} are not supported")


def _tools(tools) -> list[dict]:
    out = []
    for t in tools or ():
        if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
            out.append(t)
        elif isinstance(t, dict) and "function" in t:
            out.append({"type": "function", "function": t["function"]})
        elif isinstance(t, dict):
            out.append({"type": "function", "function": t})
        else:
            raise ValueError(f"unsupported tool: {t!r}")
    return out


def _reorder_tool_results(messages: list[dict]) -> list[dict]:
    """Each run of tool messages in the order of the preceding assistant's tool calls, when every message of the run
    names a call of that turn by tool_call_id (else the run keeps its order)."""
    out, index, i = [], {}, 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "assistant":
            index = {}
            calls = m.get("tool_calls")
            for pos, call in enumerate(calls if isinstance(calls, list) else [], start=1):
                if isinstance(call, dict) and call.get("id") is not None and str(call["id"]) not in index:
                    fn = call.get("function")
                    index[str(call["id"])] = (pos, fn.get("name") if isinstance(fn, dict) else call.get("name"))
        if m.get("role") != "tool":
            out.append(m)
            i += 1
            continue
        run, unresolved = [], False
        while i < len(messages) and messages[i].get("role") == "tool":
            tm = messages[i]
            cid = tm.get("tool_call_id", tm.get("id"))
            hit = index.get(str(cid)) if cid is not None else None
            unresolved = unresolved or hit is None
            run.append((hit[0] if hit else 0, len(run), tm, hit[1] if hit else None))
            i += 1
        if unresolved:
            out.extend(t[2] for t in run)
            continue
        for _, _, tm, name in sorted(run, key=lambda t: (t[0], t[1])):
            resolved = dict(tm)
            if name is not None:
                resolved["tool"] = name
                if "name" in resolved:
                    resolved["name"] = name
            out.append(resolved)
    return out


def _normalize(messages: list[dict], preserve_thinking) -> list[dict]:
    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise ValueError(f"preserve_thinking must be true, false or null, not {preserve_thinking!r}")
    msgs = copy.deepcopy(messages)
    for m in msgs:
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("role") not in ROLES:
            raise ValueError(f"unsupported message role {m.get('role')!r}; supported: {', '.join(ROLES)}")
        if "reasoning_content" not in m and "reasoning" in m:
            m["reasoning_content"] = m.pop("reasoning")
    if preserve_thinking is False:
        last_user = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"), -1)
        for i, m in enumerate(msgs):
            if i < last_user and m.get("role") == "assistant":
                m["reasoning_content"] = []
    return _reorder_tool_results(msgs)


class Encoder:
    """Messages to segments (encode) and segments to ids (ids). tokenizer: a `tokenizers.Tokenizer`; a second copy of
    it encodes data with its special tokens as plain text."""

    def __init__(self, tokenizer, data_tokenizer):
        self.tok = tokenizer
        self.data = data_tokenizer

    @classmethod
    def from_file(cls, tokenizer_file: str | Path) -> "Encoder":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_file))
        data = Tokenizer.from_file(str(tokenizer_file))
        data.encode_special_tokens = True
        return cls(tok, data)

    def ids(self, segments: list[Segment]) -> list[int]:
        out: list[int] = []
        for s in segments:
            out.extend(encode_text(self.tok if s.special else self.data, s.text))
        return out

    def encode(self, messages: list[dict], tools=None, *, add_generation_prompt: bool = True,
               enable_thinking=None, reasoning_effort=None, preserve_thinking=True) -> list[Segment]:
        level = effort(enable_thinking, reasoning_effort)
        msgs = _normalize(messages, preserve_thinking)
        tools = _tools(tools)
        segs: list[Segment] = []
        msgs.insert(0, {"role": "system", "content": f"Reasoning effort is set to {level}."})
        target = None
        if tools:
            if msgs[0].get("role") != "system":
                msgs.insert(0, {"role": "system", "content": ""})
            target = 0
        for i, m in enumerate(msgs):
            role = m["role"]
            if role == "system":
                self._system(segs, m, tools if i == target else None)
            elif role == "user":
                self._sp(segs, f"{IM_START}user\n")
                self._content(segs, m.get("content"))
                self._sp(segs, f"{IM_END}\n")
            elif role == "assistant":
                self._assistant(segs, m, level == "off")
            else:
                self._sp(segs, f"{IM_START}tool\n")
                self._content(segs, m.get("content"))
                self._sp(segs, f"\n{IM_END}\n")
        if add_generation_prompt:
            self._sp(segs, f"{IM_START}assistant\n")
            self._sp(segs, THINK_O)
            if level == "off":
                self._sp(segs, THINK_C)
        return segs

    def render(self, messages: list[dict], tools=None, **kwargs) -> str:
        """The encoded conversation as text (for inspection)."""
        return "".join(s.text for s in self.encode(messages, tools, **kwargs))

    @staticmethod
    def _sp(segs, text):
        if text:
            segs.append(Segment(text, True))

    @staticmethod
    def _dt(segs, text):
        if text:
            segs.append(Segment(text, False))

    def _content(self, segs, content):
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content)
            return
        if not isinstance(content, list):
            self._dt(segs, _as_text(content))
            return
        for part in content:
            if isinstance(part, str):
                self._dt(segs, part)
                continue
            kind = part.get("type")
            if kind == "text":
                self._dt(segs, part.get("text", ""))
            elif kind in ("image", "image_url"):
                self._sp(segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}")
            elif kind in ("video", "video_url"):
                self._sp(segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}")
            else:
                raise ValueError(f"unsupported content part type {kind!r}")

    def _system(self, segs, m, tools):
        self._sp(segs, f"{IM_START}system\n")
        content: list[Segment] = []
        self._content(content, m.get("content"))
        segs.extend(content)
        if tools:
            if any(s.text for s in content):
                self._sp(segs, "\n\n")
            self._sp(segs, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
            for t in tools:
                self._dt(segs, json.dumps(t, ensure_ascii=False))
                self._sp(segs, "\n")
            self._sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n")
            self._sp(segs, f"{TOOL_CALL_O}\n")
            self._dt(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                           "</parameter>\n</function>\n")
            self._sp(segs, TOOL_CALL_C)
        self._sp(segs, f"{IM_END}\n")

    def _assistant(self, segs, m, thinking_off: bool):
        self._sp(segs, f"{IM_START}assistant\n")
        content: list[Segment] = []
        self._content(content, m.get("content"))
        for order in (content, list(reversed(content))):
            for s in order:
                if not s.text:
                    continue
                if s.special:
                    break
                s.text = s.text.lstrip() if order is content else s.text.rstrip()
                if s.text:
                    break
        self._sp(segs, THINK_O)
        self._dt(segs, _reasoning_text(m.get("reasoning_content")).strip())
        self._sp(segs, THINK_C)
        segs.extend(s for s in content if s.text)
        for call in m.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call.get("function"), dict) else call
            body = ["<function=", fn.get("name", ""), ">\n"]
            for k, v in _arguments(fn.get("arguments")):
                body += ["<parameter=", _as_text(k), ">\n", _as_text(v), "\n</parameter>\n"]
            body.append("</function>\n")
            self._sp(segs, f"{TOOL_CALL_O}\n")
            self._dt(segs, "".join(body))
            self._sp(segs, TOOL_CALL_C)
        self._sp(segs, IM_END)
        self._sp(segs, "\n")
