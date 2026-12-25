# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for the community report context builder."""

import pandas as pd
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.data_model import schemas
from graphrag.index.operations.summarize_communities.graph_context.context_builder import (
    build_local_context,
)
from graphrag.index.workflows.create_community_reports import (
    _prep_claims,
    _prep_edges,
    _prep_nodes,
)
from graphrag.tokenizer.get_tokenizer import get_tokenizer


def test_claims_of_a_community_node_reach_the_context():
    nodes = pd.DataFrame({
        schemas.SHORT_ID: [0, 1, 2],
        schemas.TITLE: ["A", "B", "C"],
        schemas.DESCRIPTION: ["node a", "node b", "node c"],
        schemas.NODE_DEGREE: [1, 2, 1],
        schemas.COMMUNITY_ID: [0, 0, 0],
        schemas.COMMUNITY_LEVEL: [0, 0, 0],
    })
    edges = pd.DataFrame({
        schemas.SHORT_ID: [0, 1],
        schemas.EDGE_SOURCE: ["A", "B"],
        schemas.EDGE_TARGET: ["B", "C"],
        schemas.DESCRIPTION: ["a to b", "b to c"],
        schemas.EDGE_DEGREE: [3, 3],
    })
    # two claims about A, one about B, none about C
    claims = pd.DataFrame({
        schemas.SHORT_ID: [0, 1, 2],
        schemas.CLAIM_SUBJECT: ["A", "A", "B"],
        schemas.TYPE: ["FINE", "FRAUD", "FINE"],
        schemas.CLAIM_STATUS: ["TRUE", "TRUE", "TRUE"],
        schemas.DESCRIPTION: ["first claim on a", "second claim on a", "claim on b"],
    })

    context = build_local_context(
        _prep_nodes(nodes),
        _prep_edges(edges),
        _prep_claims(claims),
        get_tokenizer(),
        NoopWorkflowCallbacks(),
        16000,
    )

    assert len(context) == 1
    context_string = context.context_string.iloc[0]
    assert "-----Claims-----" in context_string
    for description in ["first claim on a", "second claim on a", "claim on b"]:
        assert description in context_string
