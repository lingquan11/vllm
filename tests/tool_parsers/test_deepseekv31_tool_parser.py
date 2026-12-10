# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.tool_parsers.utils import (
    run_tool_extraction,
    run_tool_extraction_streaming,
    split_string_into_token_deltas,
)
from vllm.tokenizers import get_tokenizer
from vllm.tool_parsers.deepseekv31_tool_parser import (
    DeepSeekV31ToolParser,
)

MODEL = "deepseek-ai/DeepSeek-V3.1"


@pytest.fixture(scope="module")
def deepseekv31_tokenizer():
    return get_tokenizer(tokenizer_name=MODEL)


@pytest.fixture
def parser(deepseekv31_tokenizer):
    return DeepSeekV31ToolParser(deepseekv31_tokenizer)


def test_extract_tool_calls_with_tool(parser):
    model_output = (
        "normal text"
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{"x":1}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )
    result = parser.extract_tool_calls(model_output, None)
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "foo"
    assert result.tool_calls[0].function.arguments == '{"x":1}'
    assert result.content == "normal text"


def test_extract_tool_calls_with_multiple_tools(parser):
    model_output = (
        "some prefix text"
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{"x":1}<｜tool▁call▁end｜>'
        '<｜tool▁call▁begin｜>bar<｜tool▁sep｜>{"y":2}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
        " some suffix text"
    )

    result = parser.extract_tool_calls(model_output, None)

    assert result.tools_called
    assert len(result.tool_calls) == 2

    assert result.tool_calls[0].function.name == "foo"
    assert result.tool_calls[0].function.arguments == '{"x":1}'

    assert result.tool_calls[1].function.name == "bar"
    assert result.tool_calls[1].function.arguments == '{"y":2}'

    # prefix is content
    assert result.content == "some prefix text"


@pytest.mark.parametrize("merge_count", [8, 10, 12, 16])
@pytest.mark.parametrize("args", [{"days": 3}, {"f": {"a": "b"}}, {"city": "Tokyo"}])
def test_streaming_end_tag_merged_with_call_start(parser, merge_count, args):
    # Regression test: when several tokens are merged into one delta
    # (e.g. stream_interval > 1), the end tag can share a delta with the
    # function name or the start of the arguments, and the call must
    # still be streamed instead of dropped or sent with empty arguments.
    model_output = (
        "<｜tool▁calls▁begin｜>"
        f"<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{json.dumps(args)}"
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>"
    )
    deltas = split_string_into_token_deltas(parser.model_tokenizer, model_output)
    end = max(i for i, d in enumerate(deltas) if "<｜tool▁call▁end｜>" in d)
    merged = min(merge_count, end)
    deltas[end - merged : end + 1] = ["".join(deltas[end - merged : end + 1])]

    reconstructor = run_tool_extraction_streaming(
        parser, deltas, assert_one_tool_per_delta=False
    )

    assert len(reconstructor.tool_calls) == 1
    call = reconstructor.tool_calls[0]
    assert call.function.name == "get_weather"
    assert json.loads(call.function.arguments) == args


@pytest.mark.parametrize("extra_tokens", [0, 1, 2, 3, 4])
def test_streaming_two_begins_in_one_delta_not_duplicated(parser, extra_tokens):
    # Regression test: one merged delta carries both calls' begin tags
    # and the first call's end tag, so the second call is streamed under
    # index 0 as its tokens arrive. When its end tag lands in a later
    # delta, the call must not be emitted a second time under index 1.
    model_output = (
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{"x":1}<｜tool▁call▁end｜>'
        '<｜tool▁call▁begin｜>bar<｜tool▁sep｜>{"y":2}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )
    deltas = split_string_into_token_deltas(parser.model_tokenizer, model_output)
    begins = [i for i, d in enumerate(deltas) if "<｜tool▁call▁begin｜>" in d]
    assert len(begins) == 2
    hi = min(begins[1] + extra_tokens, len(deltas) - 1)
    deltas[begins[0] : hi + 1] = ["".join(deltas[begins[0] : hi + 1])]

    reconstructor = run_tool_extraction_streaming(
        parser, deltas, assert_one_tool_per_delta=False
    )

    assert len(reconstructor.tool_calls) == 1
    call = reconstructor.tool_calls[0]
    assert call.function.name == "bar"
    assert json.loads(call.function.arguments) == {"y": 2}


@pytest.mark.parametrize("start_pick", [0, 1, 2])
@pytest.mark.parametrize("end_extra", [0, 1])
def test_streaming_delta_spanning_two_calls_flushes_first(
    parser, start_pick, end_extra
):
    # Regression test: one merged delta starts inside the first call's
    # arguments and runs to the end of the second call. The first call's
    # remaining arguments must be flushed before the parser moves on to
    # the second call; otherwise the first call stays truncated at the
    # argument prefix streamed before the merged delta while the second
    # call arrives complete.
    args1 = {"x": 1, "city": "Tokyo", "unit": "celsius"}
    args2 = {"y": 2}
    model_output = (
        "<｜tool▁calls▁begin｜>"
        f"<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{json.dumps(args1)}"
        "<｜tool▁call▁end｜>"
        f"<｜tool▁call▁begin｜>bar<｜tool▁sep｜>{json.dumps(args2)}"
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>"
    )
    deltas = split_string_into_token_deltas(parser.model_tokenizer, model_output)
    # Window starts are the deltas strictly inside the first call's
    # arguments; pick the first, middle and last of them.
    args1_text = json.dumps(args1)
    args1_start = model_output.index(args1_text)
    args1_end = args1_start + len(args1_text)
    cum = [0]
    for d in deltas:
        cum.append(cum[-1] + len(d))
    starts = [i for i in range(len(deltas)) if args1_start < cum[i] < args1_end]
    start = starts[[0, len(starts) // 2, -1][start_pick]]
    ends = [i for i, d in enumerate(deltas) if "<｜tool▁call▁end｜>" in d]
    assert len(ends) == 2
    end = min(ends[1] + end_extra, len(deltas) - 1)
    deltas[start : end + 1] = ["".join(deltas[start : end + 1])]

    reconstructor = run_tool_extraction_streaming(
        parser, deltas, assert_one_tool_per_delta=False
    )

    assert len(reconstructor.tool_calls) == 2
    first, second = reconstructor.tool_calls
    assert first.function.name == "foo"
    assert json.loads(first.function.arguments) == args1
    assert second.function.name == "bar"
    assert json.loads(second.function.arguments) == args2


@pytest.mark.parametrize("streaming", [True, False])
def test_extract_tool_calls_with_multiline_arguments(parser, streaming):
    # The model may pretty-print the JSON arguments over several lines.
    args = {"x": 1, "y": [1, 2]}
    model_output = (
        "<｜tool▁calls▁begin｜>"
        f"<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{json.dumps(args, indent=2)}"
        "<｜tool▁call▁end｜>"
        '<｜tool▁call▁begin｜>bar<｜tool▁sep｜>{"y":2}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )

    _, tool_calls = run_tool_extraction(parser, model_output, streaming=streaming)

    assert [call.function.name for call in tool_calls] == ["foo", "bar"]
    assert json.loads(tool_calls[0].function.arguments) == args
    assert json.loads(tool_calls[1].function.arguments) == {"y": 2}
