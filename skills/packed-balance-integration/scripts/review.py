"""Review one source tree and run this skill's offline contract tests only."""
import argparse
import contextlib
import html
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest


BASE = Path(__file__).resolve().parents[1]


def load_local(module, file):
    spec = importlib.util.spec_from_file_location(module, BASE/file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class Summary(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


def run_checks():
    suite = unittest.TestSuite()
    for name in ('test_adapter','test_locator','test_source'):
        module = load_local(name, 'tests/'+name+'.py')
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    result = Summary()
    with contextlib.redirect_stdout(io.StringIO()):
        suite.run(result)
    return dict(ran=result.testsRun, passed=result.passed,
                ok=bool(result.testsRun and result.wasSuccessful() and len(result.passed)==result.testsRun),
                failed=[t.id() for t,_ in result.failures+result.errors],
                skipped=[t.id() for t,_ in result.skipped])


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f2f5f8;color:#152a42;font:16px/1.55 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1080px;margin:25px auto;padding:24px 36px;background:white;border-top:5px solid #17678c}
h1{font-size:32px;letter-spacing:-.4px;margin:5px 0}h2{font-size:21px;margin:25px 0 8px}
h3{font-size:17px;margin:0 0 3px}p{margin:6px 0}
.kicker,.fine,small{color:#54677b}.kicker{font-size:15px;font-weight:600}
.stats{display:flex;flex-wrap:wrap;gap:12px 42px;border-block:1px solid #d9e3ed;padding:14px 0;margin:20px 0 5px;color:#465b6f}
.stats b{display:block;font:700 27px/1.3 Arial,sans-serif;color:#0b6081}.stats .bad{color:#a12e22}
.row{display:grid;grid-template-columns:22% 78%;border-bottom:1px solid #e3e9f1;padding:13px 0}
.row b{font-size:16px}.row i{font-style:normal;color:#18749d;font-weight:600;padding-right:8px}
code{font:14px/1.4 ui-monospace,monospace;color:#095c80;overflow-wrap:anywhere}
summary{cursor:pointer;font-size:14px;color:#465b6f}
li{margin:6px 0}.fine{font-size:14px;margin:12px 0}ol{padding-left:25px}
footer{border-top:1px solid #d9e3ed;margin-top:25px;padding-top:12px;font-size:14px;color:#54677b}
@media(max-width:720px){main{margin:0;padding:18px}.row{display:block}h1{font-size:25px}.stats{gap:12px 22px}}
@media print{body{background:white}main{padding:8px;margin:0}.row{break-inside:avoid}}
"""


def code(c):
    more=c.get('signature','')
    if c.get('via'):
        more+=' → '+c['via']
    if c.get('scope') and c['scope']!=c['symbol']:
        more+='  ('+c['scope']+')'
    return '<code>'+html.escape(f"{c['file']}:{c['line']}  ·  {c['symbol']}{more}")+'</code>'


def render(data):
    esc=html.escape
    feature=esc(data['feature'])
    tests=data['tests']
    n=sum(bool(r['candidates']) for r in data['roles'])
    cls='' if tests['ok'] else 'bad'
    parts=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">',
           '<title>'+feature+' · 框架接入检查</title><style>'+CSS+'</style></head><body><main>',
           '<div class="kicker">框架接入检查　 /　 '+esc(data['label'])+'</div>',
           '<h1>'+feature+'</h1><p>'+esc(data['goal'])+'</p>',
           f'<div class="stats"><span><b>{data["parsed"]}</b>已解析 Python 文件</span>',
           f'<span><b>{n} / {len(data["roles"])}</b>找到候选位置的环节</span>',
           f'<span><b class="{cls}">{len(tests["passed"])} / {tests["ran"]}</b>Skill 离线测试通过</span>',
           f'<span><b>{len(data["skipped"])}</b>未能解析的文件</span></div>',
           '<p class="fine">静态候选尚未确认。离线测试仅检查工具及随附范例，未运行目标工程或特性实现。</p>']
    flags=sorted({s['key']+(' = '+str(s['default']) if type(s['default']) is bool else '')
                  for s in data['switches'] if type(s['default']) is bool or not any(
                      x['key']==s['key'] and type(x['default']) is bool for x in data['switches'])})
    if flags:
        parts.append('<p>配置候选　<code>'+esc('   ·   '.join(flags[:16]))+(' … 详见 JSON' if len(flags)>16 else '')+'</code></p>')
    else:
        parts.append('<p>未识别现有配置声明，请追踪调用入口与配置解析过程。</p>')
    parts.append('<h2>目标工程的可调用接口</h2>')
    if data['callback_sites']:
        parts.append('<p>调用参数作为函数执行的位置，可优先检查是否支持回调。</p>')
        parts.extend('<p>'+code(v)+'</p>' for v in data['callback_sites'])
    if data['target_declarations']:
        parts.append('<details'+(' open' if n==0 else '')+'><summary>目标侧函数签名示例</summary>')
        parts.extend('<p>'+code(v)+'</p>' for v in data['target_declarations'])
        parts.append('</details>')
    if n<len(data['roles']):
        parts.append('<p>未覆盖的环节可用 <code>--hint 环节=符号</code> 按实际函数名复查。</p>')
    parts.append('<h2>接入位置与核对要点</h2>')
    for i,r in enumerate(data['roles'],1):
        places=r['candidates']
        parts.append(f'<div class="row"><b><i>{i:02d}</i>{esc(r["role"])}</b><div>')
        parts.append(code(places[0]) if places else '<span>需人工定位</span>')
        parts.append('<p>共 '+str(r['hits'])+' 处候选。'+esc(r['action'])+'</p>')
        if len(places)>1:
            parts.append('<details><summary>其他候选位置</summary>'+'<br>'.join(map(code,places[1:]))+'</details>')
        parts.append('</div></div>')
    provider=data.get('provider')
    if provider is not None:
        parts.append('<h2>特性侧声明与调用签名</h2>')
        parts.append(f"<p>解析 {provider['parsed']} 份文件，找到 {provider['total']} 个声明，跳过 {len(provider['skipped'])} 份文件。</p>")
        parts.extend('<p>'+code(v)+'</p>' for v in provider['declarations'])
        if provider['missing']:
            parts.append('<p>未找到指定声明　'+esc(', '.join(provider['missing']))+'</p>')
    else:
        parts.append('<p>未单独扫描特性源码。请从工程、接口声明或版本文档核对实现。</p>')
    parts.append('<h2>目标框架仍需验证</h2><ol>'+''.join('<li>'+esc(v)+'</li>' for v in data['checks'])+'</ol>')
    if data['skipped']:
        parts.append('<details><summary>未解析文件</summary>'+''.join(
            '<p><code>'+esc(s['file'])+'</code> '+esc(s['reason'])+'</p>' for s in data['skipped'])+'</details>')
    parts.append('<details><summary>离线测试明细</summary>')
    for group, label in [('failed','失败'),('skipped','跳过'),('passed','通过')]:
        for name in tests[group]:
            parts.append('<p>'+label+'　<code>'+esc(name)+'</code></p>')
    parts.append('</details><footer>脚本按符号、调用形式和作用域筛选候选位置，实际执行路径须结合启动配置核对。</footer></main></body></html>')
    return ''.join(parts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    locator=load_local('feature_locator','scripts/locate.py')
    locator.options(p)
    p.add_argument('--label',default='源码快照',help='short display name without private identifiers')
    p.add_argument('--out',required=True,type=Path,help='new local directory')
    args=p.parse_args()
    try:
        data=locator.scan(**{k:v for k,v in vars(args).items() if k not in ('out','label')})
        data.update(tests=run_checks(),label=args.label)
        body=render(data)
        args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name,content in [('review.json',json.dumps(data,ensure_ascii=False,indent=2)),('review.html',body)]:
            with (args.out/name).open('x',encoding='utf-8') as stream:
                stream.write(content+'\n')
    except (OSError,ValueError) as exc:
        p.error(str(exc))
    print(data['feature'], data['parsed'],'files,',len(data['tests']['passed']),'tests passed')
    return 0 if locator.has_source(data) and data['tests']['ok'] else 1


if __name__=='__main__':
    sys.exit(main())
