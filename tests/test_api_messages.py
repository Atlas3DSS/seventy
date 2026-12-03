import pytest

from seventy.api.chat import TemplateError, template_messages


def call(args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": args}}]}


def test_tool_call_arguments_are_parsed_without_changing_the_request():
    msgs = [{"role": "user", "content": "hi"}, call('{"a": 1}'), call(""), call(None), call({"b": 2})]
    out = template_messages(msgs)
    assert [m["tool_calls"][0]["function"]["arguments"] for m in out[1:]] == [{"a": 1}, {}, {}, {"b": 2}]
    assert out[0] is msgs[0]
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'


@pytest.mark.parametrize("bad", ['{"a": ', "[1, 2]", '"text"'])
def test_bad_tool_call_arguments_are_a_request_error(bad):
    with pytest.raises(TemplateError):
        template_messages([call(bad)])


def test_template_options_merge_key_by_key():
    """The server defaults (for example the panel's preserve_thinking) stay unless a request sets the same key; the
    OpenAI field reasoning_effort counts unless the request's chat_template_kwargs set it."""
    from seventy.api.server import template_kwargs

    defaults = {"preserve_thinking": True, "reasoning_effort": "medium"}
    assert template_kwargs(defaults, {}) == defaults
    assert template_kwargs(defaults, {"chat_template_kwargs": {"enable_thinking": False}}) == {
        "preserve_thinking": True, "reasoning_effort": "medium", "enable_thinking": False}
    assert template_kwargs(defaults, {"reasoning_effort": "low"})["reasoning_effort"] == "low"
    both = {"reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "xhigh", "preserve_thinking": False}}
    assert template_kwargs(defaults, both) == {"preserve_thinking": False, "reasoning_effort": "xhigh"}
