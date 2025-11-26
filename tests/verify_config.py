"""
Quick verification that the fixed hierarchy is working.
This script confirms the configuration and shows what will happen.
"""

import logging

from finrag.config import FinRAGConfig

logger = logging.getLogger(__name__)

def verify_fixed_hierarchy_config():
    """Verify that the default configuration uses fixed hierarchy."""
    
    logger.info("%s", "=" * 80)
    logger.info("FIXED HIERARCHY CONFIGURATION VERIFICATION")
    logger.info("%s", "=" * 80)
    logger.info("")
    
    # Create default config
    config = FinRAGConfig()
    
    logger.info("Default Configuration Settings:")
    logger.info("  tree_depth: %s", config.tree_depth)
    logger.info("  use_metadata_clustering: %s", config.use_metadata_clustering)
    logger.info("  metadata_keys: %s", config.metadata_keys)
    logger.info("")
    
    # Verify it's correct for fixed hierarchy
    if config.tree_depth == 4 and config.use_metadata_clustering:
        logger.info("CONFIRMED: Fixed hierarchy is enabled by default")
        logger.info("")
        logger.info("When you run metadata_clustering_example.py, you will get:")
        logger.info("  - 5 layers (0-4)")
        logger.info("  - Layer 0: (sector, company, year)")
        logger.info("  - Layer 1: (sector, company, year)")
        logger.info("  - Layer 2: (sector, company, all)")
        logger.info("  - Layer 3: (sector, all, all)")
        logger.info("  - Layer 4: (all, all, all)")
        logger.info("")
        logger.info("Expected console output:")
        logger.info("  Level 1 grouping by ['sector', 'company', 'year']: X groups")
        logger.info("  Level 2 grouping by ['sector', 'company']: X groups")
        logger.info("  Level 3 grouping by ['sector']: X groups")
        logger.info("  Level 4 grouping by []: 1 groups")
        logger.info("")
        logger.info("%s", "=" * 80)
        logger.info("Ready to run: python examples/metadata_clustering_example.py")
        logger.info("%s", "=" * 80)
    else:
        logger.warning("Fixed hierarchy may not be enabled")
        logger.warning("  Expected: tree_depth=4, use_metadata_clustering=True")
        logger.warning(
            "  Got: tree_depth=%s, use_metadata_clustering=%s",
            config.tree_depth,
            config.use_metadata_clustering,
        )

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    verify_fixed_hierarchy_config()
