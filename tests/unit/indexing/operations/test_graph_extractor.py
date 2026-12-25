# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for graph extraction gleaning and response parsing.

Validates that the last record of a response, which the extraction prompt
ends with the completion delimiter instead of a record delimiter, is neither
fused with the first record of a gleaning response nor parsed with the
completion delimiter attached to it.
"""

import pytest
from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
from graphrag.prompts.index.extract_graph import GRAPH_EXTRACTION_PROMPT
from graphrag_llm.completion import create_completion
from graphrag_llm.config import LLMProviderType, ModelConfig

FIRST = (
    '("entity"<|>CENTRAL INSTITUTION<|>ORGANIZATION<|>The Central Institution'
    " sets rates)##\n"
    '("relationship"<|>MARTIN SMITH<|>CENTRAL INSTITUTION<|>Martin Smith'
    " chairs it<|>9)\n<|COMPLETE|>"
)
GLEANED = '("entity"<|>ALICE CHEN<|>PERSON<|>Alice Chen is a reporter)\n<|COMPLETE|>'


async def _extract(
    responses: list[str], max_gleanings: int
) -> tuple[list[str], list[tuple[str, float]]]:
    model = create_completion(
        ModelConfig(
            type=LLMProviderType.MockLLM,
            model_provider="openai",
            model="gpt-4o",
            mock_responses=responses,  # type: ignore
        )
    )
    extractor = GraphExtractor(
        model=model, prompt=GRAPH_EXTRACTION_PROMPT, max_gleanings=max_gleanings
    )
    entities, relationships = await extractor(
        "some text", ["organization", "person"], "tu1"
    )
    return (
        list(entities["title"]),
        list(zip(relationships["source"], relationships["weight"], strict=True)),
    )


@pytest.mark.parametrize(
    ("responses", "max_gleanings", "expected_entities"),
    [
        pytest.param(
            [FIRST, GLEANED],
            1,
            ["CENTRAL INSTITUTION", "ALICE CHEN"],
            id="gleaned_record_kept",
        ),
        pytest.param([FIRST], 0, ["CENTRAL INSTITUTION"], id="single_response"),
    ],
)
async def test_last_record_is_terminated_by_the_completion_delimiter(
    responses: list[str], max_gleanings: int, expected_entities: list[str]
):
    entities, relationships = await _extract(responses, max_gleanings)

    assert entities == expected_entities
    # the weight is the model's score, not the fallback for an unparsable one
    assert relationships == [("MARTIN SMITH", 9.0)]
