"""Execute original assertion scripts plus integration checks (no pytest needed)."""
import os,sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
env={**os.environ,"PYTHONPATH":str(root)}
tests=sorted((root/"tests/generation").glob("test_*.py"))+[root/"tests/test_integration.py"]
failed=[]
for p in tests:
    print("\n==",p.relative_to(root),"==",flush=True)
    status=subprocess.run([sys.executable,str(p)],cwd=root,env=env).returncode
    if status: failed.append(p.name)
print(f"Scripts passed: {len(tests)-len(failed)}/{len(tests)}; failed: {failed}")
sys.exit(bool(failed))
