"""Test script to verify the fixed hierarchical tree structure."""

import logging

from finrag import FinRAG, FinRAGConfig


logger = logging.getLogger(__name__)

def test_fixed_hierarchy():
    """Test that the tree builds with the fixed hierarchical structure."""
    
    # Initialize FinRAG with fixed hierarchy settings
    config = FinRAGConfig(
        tree_depth=4,
        use_metadata_clustering=True,
        max_cluster_size=50,
        min_cluster_size=3
    )
    
    finrag = FinRAG(config)
    
    # Create sample documents with metadata
    sample_docs = [
        # Technology sector, Apple, 2023
        "Apple Inc. reported strong revenue growth in Q1 2023. Sector: Technology, Company: Apple, Year: 2023",
        "Apple's iPhone sales exceeded expectations in 2023. Sector: Technology, Company: Apple, Year: 2023",
        
        # Technology sector, Apple, 2022
        "Apple announced new products in 2022. Sector: Technology, Company: Apple, Year: 2022",
        
        # Technology sector, Microsoft, 2023
        "Microsoft Azure revenue grew 30% in 2023. Sector: Technology, Company: Microsoft, Year: 2023",
        "Microsoft's cloud business is thriving in 2023. Sector: Technology, Company: Microsoft, Year: 2023",
        
        # Finance sector, JPMorgan, 2023
        "JPMorgan reported record profits in 2023. Sector: Finance, Company: JPMorgan, Year: 2023",
        
        # Finance sector, Goldman Sachs, 2022
        "Goldman Sachs investment banking revenue in 2022. Sector: Finance, Company: Goldman Sachs, Year: 2022",
    ]
    
    logger.info("Adding documents to FinRAG...")
    finrag.add_documents(sample_docs)
    
    logger.info("")
    logger.info("%s", "=" * 80)
    logger.info("TREE STATISTICS")
    logger.info("%s", "=" * 80)
    
    stats = finrag.get_statistics()
    logger.info("Total nodes: %s", stats['total_nodes'])
    logger.info("Leaf nodes: %s", stats['leaf_nodes'])
    logger.info("Root nodes: %s", stats['root_nodes'])
    logger.info("Tree depth: %s", stats['tree_depth'])
    logger.info("Nodes per level:")
    for level in sorted(stats['levels'].keys()):
        logger.info("  Level %s: %s nodes", level, stats['levels'][level])

    logger.info("")
    logger.info("%s", "=" * 80)
    logger.info("METADATA VERIFICATION BY LEVEL")
    logger.info("%s", "=" * 80)
    
    # Analyze metadata at each level
    for level in range(stats['tree_depth'] + 1):
        logger.info("Level %s:", level)
        nodes_at_level = [node for node in finrag.tree.all_nodes.values() if node.level == level]
        
        if nodes_at_level:
            metadata_examples = []
            for node in nodes_at_level[:5]:  # Show first 5 nodes
                metadata = node.metadata
                sector = metadata.get('sector', 'unknown')
                company = metadata.get('company', 'unknown')
                year = metadata.get('year', 'unknown')
                metadata_examples.append(f"({sector}, {company}, {year})")
            
            logger.info("  Total nodes: %s", len(nodes_at_level))
            logger.info("  Sample metadata: %s", ", ".join(metadata_examples))

    logger.info("")
    logger.info("%s", "=" * 80)
    logger.info("EXPECTED STRUCTURE")
    logger.info("%s", "=" * 80)
    logger.info("Layer 0: (Sector, Company, Year) - Raw documents")
    logger.info("Layer 1: (Sector, Company, Year) - Year-level summaries")
    logger.info("Layer 2: (Sector, Company, all) - Company-level summaries")
    logger.info("Layer 3: (Sector, all, all) - Sector-level summaries")
    logger.info("Layer 4: (all, all, all) - Global summary")

    logger.info("")
    logger.info("%s", "=" * 80)
    logger.info("Fixed hierarchical structure test complete.")
    logger.info("%s", "=" * 80)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_fixed_hierarchy()
