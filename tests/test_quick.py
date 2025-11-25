"""Quick test to verify the example works."""

import logging

from examples.metadata_clustering_example import get_tree_depth
from finrag import FinRAG
from finrag.config import FinRAGConfig


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Simple test document
test_docs = [
    "Apple Inc. 2023 Annual Report - Technology Sector. Revenue was $383 billion."
]

logger.info("Testing metadata clustering example fix...")
logger.info("")

# Test with metadata clustering
config = FinRAGConfig()
config.use_metadata_clustering = True

finrag = FinRAG(config=config)
finrag.add_documents(test_docs)

# Test the helper function
num_layers = get_tree_depth(finrag.tree)
logger.info("Tree depth calculation works: %s layer(s)", num_layers)

# Test accessing nodes by level
for level in range(num_layers):
    nodes_at_level = [n for n in finrag.tree.all_nodes.values() if n.level == level]
    logger.info("Level %s: %s node(s)", level, len(nodes_at_level))

logger.info("")
logger.info("All tests passed. The example file should work now.")
