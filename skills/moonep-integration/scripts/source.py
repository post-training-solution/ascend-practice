"""Read pinned public references, verify SHA-256, optionally save a new source tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

INDEX = Path(__file__).resolve().parents[1] / 'references' / 'public.json'


def location(url):
    match = re.fullmatch(
        r'https://github\.com/([\w-]+/[\w.-]+)/blob/([0-9a-f]{40})/([\w./-]+)', url)
    if not match or any(x in ('', '.', '..') for x in match[3].split('/')):
        raise ValueError(f'需要固定提交的 GitHub 文件链接 {url}')
    repo, sha, path = match.groups()
    return Path(sha) / path, f'https://raw.githubusercontent.com/{repo}/{sha}/{path}'


def fetch(url):
    # -q must be first. Ignore curlrc, send no login data, and do not follow redirects.
    result = subprocess.run(
        ['curl', '-qfsS', '--proto', '=https', '--max-time', '35',
         '--max-filesize', '3145728', '--retry', '1', url], capture_output=True)
    if result.returncode:
        raise ValueError(f'{url} {result.stderr.decode(errors="replace").strip()}')
    return result.stdout


def verify(index, folder=None):
    def read(item):
        link, digest = item
        path, raw = location(link)
        data = fetch(raw) if folder is None else (folder / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'SHA-256 不符，请从公开 PR 重新核对版本 {link}')
        return path, data

    if not index:
        raise ValueError('缺少公开源码清单')
    with ThreadPoolExecutor(max_workers=4) as pool:
        checked = dict(pool.map(read, index.items()))
    if len(checked) != len(index):
        raise ValueError('清单包含重复的导出路径')
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--out', type=Path, help='将全部校验通过的公开文件写入新目录，按提交分开')
    group.add_argument('folder', nargs='?', type=Path, help='离线复核此前导出的目录')
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error('请指定尚不存在的目录')
    try:
        files = verify(json.loads(INDEX.read_text(encoding='utf-8')), args.folder)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            for relative, data in files.items():
                path = args.out / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as output:
                    output.write(data)
        for path in files:
            print('OK', (args.folder or args.out or Path()) / path)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
