# Running FinRAG with Pathway on WSL

## The Issue

Pathway requires **Linux/Unix** to run. If you see this error on Windows:

```
This is not the real Pathway package.
Visit https://pathway.com/developers/ to get Pathway.
```

You're running Python from Windows, but need to run it from **WSL (Windows Subsystem for Linux)**.

## Solution: Run from WSL

### 1. Ensure WSL is Set Up

You already have WSL since your project is at `\\wsl.localhost\Ubuntu\home\takshay\Finrag`

### 2. Open WSL Terminal

**Option A: Windows Terminal**
```powershell
wsl
```

**Option B: VS Code**
1. Press `Ctrl+Shift+P`
2. Type "WSL: Connect to WSL"
3. Select your Ubuntu distribution

### 3. Navigate to Your Project

```bash
cd /home/takshay/Finrag
```

### 4. Set Up Python Environment in WSL

```bash
# Check Python version
python3 --version

# Create virtual environment (recommended)
python3 -m venv venv

# Activate it
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 5. Install Pathway in WSL

```bash
pip install 'pathway[xpack-llm]'
```

### 6. Verify Installation

```bash
python3 -c "import pathway as pw; print('Pathway version:', pw.__version__)"
```

Should output something like:
```
Pathway version: 0.x.x
```

### 7. Run Your Code

```bash
# Run tests
python tests/test_vectorstore_implementation.py

# Run examples
python examples/pathway_vectorstore_example.py

# Run your application
python your_script.py
```

## VS Code Configuration

### Use WSL Python Interpreter

1. Press `Ctrl+Shift+P`
2. Type "Python: Select Interpreter"
3. Choose the interpreter from WSL (e.g., `/home/takshay/Finrag/venv/bin/python`)

### Integrated Terminal in WSL

1. Press `Ctrl+Shift+P`
2. Type "Terminal: Select Default Profile"
3. Choose "WSL"

Now your integrated terminal will open in WSL automatically.

## Automatic Fallback

The FinRAG implementation automatically falls back to NumPy if Pathway is unavailable:

```python
from finrag.vectorstore import PathwayVectorStore

# Works on both Windows (NumPy) and WSL (Pathway)
store = PathwayVectorStore()
store.add_nodes(nodes)
store.build_index()

# Automatically uses:
# - Pathway (if on Linux/WSL)
# - NumPy (if on Windows or Pathway unavailable)
```

You'll see a warning if running on Windows:
```
WARNING: Running on Windows - Pathway requires Linux/WSL.
Using NumPy fallback. For full features, run from WSL.
```

## Quick Test

### From Windows (NumPy fallback):
```powershell
python tests\test_vectorstore_implementation.py
```
Output: `Backend: NumPy`

### From WSL (Full Pathway):
```bash
python tests/test_vectorstore_implementation.py
```
Output: `Backend: Pathway`

## Performance Comparison

| Feature | Windows (NumPy) | WSL (Pathway) |
|---------|----------------|---------------|
| Basic search | ✅ Works | ✅ Works |
| Speed (small) | Fast | Fast |
| Speed (large) | Good | Better |
| Streaming mode | ❌ Not available | ✅ Available |
| HTTP API | ❌ Not available | ✅ Available |
| Real-time updates | ❌ Not available | ✅ Available |

## Recommendations

### For Development
- Use WSL for full features
- Windows works for testing (NumPy fallback)

### For Production
- Deploy on Linux server
- Use Pathway's streaming mode
- Enable HTTP REST API

### For Testing
- Windows is fine (automatic fallback)
- WSL for integration tests
- Both platforms supported

## Troubleshooting

### "Pathway not found" in WSL

```bash
# Make sure you're in WSL, not Windows
uname -s  # Should output: Linux

# Check Python location
which python3  # Should be: /usr/bin/python3 or similar

# Reinstall Pathway
pip uninstall pathway
pip install 'pathway[xpack-llm]'
```

### VS Code Using Wrong Python

1. Check terminal type: Should show "WSL" or "Ubuntu"
2. Select WSL interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter"
3. Restart VS Code if needed

### Import Error in WSL

```bash
# Install in WSL environment
source venv/bin/activate  # If using venv
pip install 'pathway[xpack-llm]'

# Verify
python3 -c "from pathway.xpacks.llm.vector_store import VectorStoreServer; print('Success!')"
```

## Example: Running with WSL

```bash
# 1. Open WSL terminal
wsl

# 2. Navigate to project
cd /home/takshay/Finrag

# 3. Activate environment
source venv/bin/activate

# 4. Run your code
python examples/pathway_vectorstore_example.py
```

You should see:
```
✓ Pathway VectorStore initialized
✓ Index built
Backend: Pathway
```

## Summary

- **Windows**: Works with NumPy fallback ✅
- **WSL**: Full Pathway support ✅✅✅
- **Automatic detection**: Code adapts to platform ✅
- **No code changes needed**: Same API on both ✅

**Recommended**: Run from WSL for best performance and full features!
