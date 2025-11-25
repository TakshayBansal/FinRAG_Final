"""Test to verify metadata propagation up the tree."""

import logging

from finrag import FinRAG
from finrag.config import FinRAGConfig


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Test document with clear metadata
test_doc = """
Apple Inc. 2023 Annual Report - Technology Sector

Financial Performance:
Apple Inc. reported strong results for fiscal year 2023. Revenue reached $383 billion,
with iPhone sales driving the majority of growth. Services revenue also expanded significantly.

The technology sector leader continues to innovate with new products including the iPhone 15,
Apple Watch Series 9, and Vision Pro. The company maintains its position as a technology
sector pioneer with continued investment in research and development.
""" * 5  # Repeat to create enough content for multiple chunks

logger.info("Testing metadata propagation in RAPTOR tree...")
logger.info("%s", "=" * 80)

# Initialize with metadata clustering
config = FinRAGConfig()
config.use_metadata_clustering = True

finrag = FinRAG(config=config)
finrag.add_documents([test_doc])

# Check metadata at each layer
tree = finrag.tree

# Helper to get tree depth
def get_tree_depth(tree):
    if not tree.all_nodes:
        return 0
    max_level = max(node.level for node in tree.all_nodes.values())
    return max_level + 1

num_layers = get_tree_depth(tree)

logger.info("Tree has %s layers", num_layers)
logger.info("Metadata at each layer:")
logger.info("%s", "-" * 80)

for level in range(num_layers):
    nodes_at_level = [n for n in tree.all_nodes.values() if n.level == level]
    logger.info("Layer %s: %s nodes", level, len(nodes_at_level))
    
    # Sample a few nodes to check metadata
    sample_size = min(3, len(nodes_at_level))
    for i, node in enumerate(nodes_at_level[:sample_size]):
        logger.info("  Node %s:", i + 1)
        logger.info("    - Text preview: %s...", node.text[:80])
        if hasattr(node, 'metadata') and node.metadata:
            logger.info("    - Sector: %s", node.metadata.get('sector', 'NOT SET'))
            logger.info("    - Company: %s", node.metadata.get('company', 'NOT SET'))
            logger.info("    - Year: %s", node.metadata.get('year', 'NOT SET'))
        else:
            logger.info("    - Metadata: None or empty")

logger.info("%s", "=" * 80)
logger.info("Test completed.")
logger.info("Expected result:")
logger.info("  - Layer 0: Should have sector='technology', company='Apple Inc', year='2023'")
logger.info("  - Layer 1+: Should inherit sector='technology', company='Apple Inc', year='2023'")
logger.info("If higher layers show 'NOT SET' or 'unknown', metadata propagation failed.")
