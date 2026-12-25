# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for claim extraction gleaning and response parsing.

Validates that claims returned by gleaning passes are kept and that a
response without claims does not produce a blank claim.
"""

import pytest
from graphrag.index.operations.extract_covariates.claim_extractor import (
    ClaimExtractor,
)
from graphrag.prompts.index.extract_claims import EXTRACT_CLAIMS_PROMPT
from graphrag_llm.completion import create_completion
from graphrag_llm.config import LLMProviderType, ModelConfig

FIRST = (
    "(COMPANY A<|>GOVERNMENT AGENCY B<|>ANTI-COMPETITIVE PRACTICES<|>TRUE"
    "<|>2022-01-10T00:00:00<|>2022-01-10T00:00:00<|>Company A was fined"
    "<|>quote one)\n<|COMPLETE|>"
)
GLEANED = (
    "(PERSON C<|>NONE<|>CORRUPTION<|>SUSPECTED<|>2015-01-01T00:00:00"
    "<|>2015-12-30T00:00:00<|>Person C was suspected of corruption"
    "<|>quote two)\n<|COMPLETE|>"
)


async def _extract_subjects(responses: list[str], max_gleanings: int) -> list[str]:
    model = create_completion(
        ModelConfig(
            type=LLMProviderType.MockLLM,
            model_provider="openai",
            model="gpt-4o",
            mock_responses=responses,  # type: ignore
        )
    )
    extractor = ClaimExtractor(
        model=model,
        extraction_prompt=EXTRACT_CLAIMS_PROMPT,
        max_gleanings=max_gleanings,
    )
    result = await extractor(
        texts=["some text"],
        entity_spec="organization, person",
        resolved_entities={},
        claim_description="red flags",
    )
    return [claim["subject_id"] for claim in result.output]


@pytest.mark.parametrize(
    ("responses", "max_gleanings", "expected_subjects"),
    [
        pytest.param([FIRST, GLEANED], 1, ["COMPANY A", "PERSON C"], id="gleaned"),
        pytest.param([FIRST, "<|COMPLETE|>"], 1, ["COMPANY A"], id="empty_gleaning"),
        pytest.param(["<|COMPLETE|>"], 0, [], id="no_claims"),
    ],
)
async def test_gleaned_claims_are_kept_and_blank_ones_dropped(
    responses: list[str], max_gleanings: int, expected_subjects: list[str]
):
    assert await _extract_subjects(responses, max_gleanings) == expected_subjects
