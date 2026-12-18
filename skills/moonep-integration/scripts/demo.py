"""Stage a self-contained, CPU-only example and run its feature toggle checks."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='new local directory')
    args = parser.parse_args()
    assets=Path(__file__).resolve().parents[1]/'assets'
    try:
        args.out.mkdir(exist_ok=False, parents=True, mode=0o700)
        for src in (assets/'example').rglob('*.py'):
            dest=args.out/src.relative_to(assets/'example')
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,dest)
        shutil.copyfile(assets/'adapter.py',args.out/'framework/adapter.py')
        # Never run tests from the inspected project. -E also ignores PYTHONOPTIMIZE.
        subprocess.run([sys.executable,'-E','-s','-B','run.py'],cwd=args.out,
                       check=True,stdout=subprocess.DEVNULL,timeout=120)
        data=json.loads((args.out/'result.json').read_text(encoding='utf-8'))
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print('离线模拟对照通过，结果已写入 result.json。未执行真实设备训练。')
    print(json.dumps(data,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
