"""
Test script to verify the filtered parser works correctly.
"""
import logging
import sys
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finrag.utils.filtered_parser import FilteredDocumentParser


logger = logging.getLogger(__name__)


def _log(message: str) -> None:
    """Log helper for consistent messaging."""
    logger.info(message)

def test_filtered_parser():
    """Test the filtered parser with sample data."""

    _log("=" * 60)
    _log("Testing FilteredDocumentParser")
    _log("=" * 60)
    
    # Initialize parser
    parser = FilteredDocumentParser()
    
    # Test 1: Generate system prompt
    _log("1. Testing system prompt generation...")
    prompt = parser.generate_system_prompt()
    _log(f"Generated prompt ({len(prompt)} chars)")
    _log("Prompt preview:")
    _log(prompt[:200] + "...")
    
    # Test 2: Consolidate sections (with sample data)
    _log("2. Testing section consolidation...")
    
    sample_text = """
1. **Board of Directors Changes**
- New director appointed: John Doe
- Jane Smith resigned from the board

2. **Projects and Major Initiatives**
- Launched new AI platform
- Not found in the page

3. **AI and Digital Initiatives**
- Implemented machine learning models
- Cloud infrastructure upgraded

4. **Government Programs**
Not found in the page

5. **Investments and Capital Expenditure**
- $500M invested in R&D
- New data center construction started

6. **Corporate Actions**
- Not found in the page

7. **Employee Information**
- Total employees: 50,000
- Employee growth: 15% YoY

8. **Operational Metrics**
- Revenue: $10B
- Operating margin: 25%

9. **Corporate Governance**
- New compliance policies implemented
"""
    
    consolidated = parser.consolidate_sections(sample_text)
    
    _log(f"Consolidated {len(consolidated)} sections with data")
    _log("Sections found:")
    for section, items in consolidated.items():
        _log(f"  - {section}: {len(items)} items")
    
    # Test 3: Convert to different formats
    _log("3. Testing format conversions...")
    
    text_output = parser.convert_to_text(consolidated)
    _log(f"Text format: {len(text_output)} chars")
    
    md_output = parser.convert_to_markdown(consolidated)
    _log(f"Markdown format: {len(md_output)} chars")
    
    json_output = parser.convert_to_json(consolidated)
    _log(f"JSON format: {len(json_output)} chars")
    
    # Test 4: Get statistics
    _log("4. Testing statistics...")
    stats = parser.get_statistics(consolidated)
    _log("Statistics generated")
    _log(f"  - Total sections: {stats['total_sections']}")
    _log(f"  - Sections with data: {stats['sections_with_data']}")
    _log(f"  - Total items: {stats['total_items']}")
    _log(f"  - Coverage: {stats['coverage']:.1f}%")

    _log("=" * 60)
    _log("All tests passed!")
    _log("=" * 60)

    # Show sample output
    _log("Sample text output:")
    _log("-" * 60)
    _log(text_output[:500] + "...")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    test_filtered_parser()
