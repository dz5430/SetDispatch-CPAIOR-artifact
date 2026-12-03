"""Check source syntax and the existing independent heuristic/feature tests."""
from pathlib import Path
import ast,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for directory in ['src','scripts','tests','historical']:
    for path in (ROOT/directory).rglob('*.py'):ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
print('Source syntax passed.',flush=True)
if '--syntax-only' not in sys.argv:
    env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src');env['COST_FEATURE_VERSION']='v2';env['COST_FEATURES']='v2'
    subprocess.run([sys.executable,'-m','pytest','-q','tests/test_cost_heuristics.py','tests/test_cost_features.py','tests/test_cost_features_slack.py'],cwd=ROOT,env=env,check=True)
