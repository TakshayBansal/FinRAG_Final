import sys
import platform


def check_environment():
    """Check if environment is suitable for Pathway."""
    print("="*70)
    print("Pathway Environment Check")
    print("="*70)
    print()
    
    # System info
    system = platform.system()
    python_version = platform.python_version()
    python_impl = platform.python_implementation()
    
    print(f"System: {system}")
    print(f"Python: {python_impl} {python_version}")
    print(f"Platform: {platform.platform()}")
    print()
    
    # Check if on Windows
    if system == "Windows":
        print("❌ Running on Windows")
        print()
        print("Pathway requires Linux/Unix to run.")
        print()
        print("Options:")
        print("  1. Run from WSL (Windows Subsystem for Linux) - RECOMMENDED")
        print("     - Open WSL terminal: wsl")
        print("     - Navigate to project: cd /home/takshay/Finrag")
        print("     - Run your code from there")
        print()
        print("  2. Use NumPy fallback (automatic)")
        print("     - Works on Windows")
        print("     - Slightly slower for large datasets")
        print("     - No streaming/HTTP features")
        print()
        print("See docs/WSL_SETUP.md for detailed instructions.")
        print()
        return False
    
    # Check Python version
    version_tuple = tuple(map(int, python_version.split('.')))
    if version_tuple < (3, 8):
        print(f"❌ Python {python_version} is too old")
        print("Pathway requires Python 3.8 or higher")
        print()
        return False
    else:
        print(f"✅ Python {python_version} is compatible")
    
    # Try importing Pathway
    print()
    print("Checking Pathway installation...")
    try:
        import pathway as pw
        print(f"✅ Pathway installed: version {pw.__version__}")
        
        # Check if xpack-llm is available
        try:
            from pathway.xpacks.llm.vector_store import VectorStoreServer
            print("✅ Pathway xpack-llm available (VectorStore ready)")
            print()
            print("🎉 Your environment is fully configured for Pathway!")
            print()
            print("You can use:")
            print("  - PathwayVectorStore for efficient vector search")
            print("  - PathwayVectorStoreServer for HTTP REST API")
            print("  - Streaming mode for real-time updates")
            return True
        except ImportError:
            print("⚠️  Pathway xpack-llm not found")
            print("Install with: pip install 'pathway[xpack-llm]'")
            print()
            return False
            
    except ImportError as e:
        print(f"❌ Pathway not installed: {e}")
        print()
        print("Install Pathway:")
        if system == "Linux" or system == "Darwin":
            print("  pip install 'pathway[xpack-llm]'")
        else:
            print("  Pathway requires Linux - use WSL on Windows")
        print()
        print("Fallback: NumPy-based search will be used automatically")
        return False


def main():
    """Main entry point."""
    success = check_environment()
    
    print("="*70)
    print()
    
    if success:
        print("✅ Ready to use Pathway!")
        print()
        print("Try:")
        print("  python tests/test_vectorstore_implementation.py")
        print("  python examples/pathway_vectorstore_example.py")
        sys.exit(0)
    else:
        print("ℹ️  FinRAG will work with NumPy fallback")
        print()
        print("For full Pathway features:")
        print("  - On Windows: Run from WSL (see docs/WSL_SETUP.md)")
        print("  - On Linux: pip install 'pathway[xpack-llm]'")
        sys.exit(1)


if __name__ == "__main__":
    main()
