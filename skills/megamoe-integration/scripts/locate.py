"""Read-only Python integration inventory. No target or provider code is imported."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import sys
import tokenize

BASE = Path(__file__).resolve().parents[1]
DEFAULT = BASE / 'references' / 'anchors.json'
IGNORE = {'__pycache__', 'node_modules', 'venv', 'site-packages', 'build', 'dist'}
TESTS = {'test', 'tests', 'testing'}


def read_profile(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    def strings(x):
        return isinstance(x, list) and all(isinstance(s, str) and s.strip() for s in x)
    if (not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k].strip()
            for k in ('feature', 'goal')) or not strings(data.get('checks')) or
            not isinstance(data.get('roles'), list) or not data['roles']):
        raise ValueError('profile 需要 feature、goal、roles 和 checks')
    names = set()
    for row in data['roles']:
        if (not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip()
                for k in ('role','action')) or row['role'] in names
                or not strings(row.get('terms', []))):
            raise ValueError('role 不可重复，需有 action 和可选的 terms 字符串数组')
        names.add(row['role'])
    return data


def key(s):
    return re.sub(r'[\W_]+', '', s.casefold())


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return (dotted(node.value)+'.'+node.attr).lstrip('.')
    return ''


def boolean(node):
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return node.value
    if isinstance(node, ast.Call):
        for kw in node.keywords:
            if kw.arg == 'default':
                return boolean(kw.value)


def signature(a):
    # Keep parameter kinds and requiredness. Never serialize actual defaults.
    normal = a.posonlyargs + a.args
    args = []
    for n, arg in enumerate(normal):
        args.append(arg.arg + ('=…' if n >= len(normal)-len(a.defaults) else ''))
        if n+1 == len(a.posonlyargs):
            args.append('/')
    if a.vararg:
        args.append('*'+a.vararg.arg)
    elif a.kwonlyargs:
        args.append('*')
    args.extend(k.arg + ('=…' if d is not None else '') for k,d in zip(a.kwonlyargs,a.kw_defaults))
    if a.kwarg:
        args.append('**'+a.kwarg.arg)
    return '('+', '.join(args)+')'


class Walk(ast.NodeVisitor):
    def __init__(self, file, emit):
        self.file, self.emit = file, emit
        self.stack = []
        self.aliases = [{}]
        self.parameters = []

    def mark(self, n, kind, symbol, **extra):
        if symbol:
            self.emit(dict(file=self.file,line=n.lineno,scope='.'.join(self.stack),
                           kind=kind,symbol=symbol,**extra))

    def visit_ClassDef(self, n):
        self.stack.append(n.name)
        self.aliases.append({})
        self.parameters.append(set() if isinstance(n,ast.ClassDef) else
                               {a.arg for a in n.args.posonlyargs+n.args.args+n.args.kwonlyargs})
        if isinstance(n, ast.ClassDef):
            self.mark(n,'class','.'.join(self.stack))
        else:
            self.mark(n,'def','.'.join(self.stack),signature=signature(n.args),
                      asynchronous=isinstance(n,ast.AsyncFunctionDef))
            pos = n.args.posonlyargs + n.args.args
            for a,default in zip(pos[len(pos)-len(n.args.defaults):]+n.args.kwonlyargs,
                                 n.args.defaults+n.args.kw_defaults):
                if boolean(default) is not None or dotted(a.annotation)=='bool':
                    self.mark(a, 'flag', a.arg, default=boolean(default))
        self.generic_visit(n)
        self.aliases.pop()
        self.parameters.pop()
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef

    def visit_Import(self, n):
        for a in n.names:
            self.aliases[-1][a.asname or a.name.split('.')[0]] = a.name if a.asname else a.name.split('.')[0]
            self.mark(n,'import',a.name)

    def visit_ImportFrom(self,n):
        for a in n.names:
            full = '.'*n.level + ((n.module+'.') if n.module else '') + a.name
            self.aliases[-1][a.asname or a.name] = full
            self.mark(n,'import',full)

    def visit_Call(self,n):
        name = dotted(n.func)
        base, _, tail = name.partition('.')
        mod = next((m[base] for m in reversed(self.aliases) if base in m),None)
        if self.parameters and base in self.parameters[-1]:
            mod=None
            if not tail:
                self.mark(n,'callback',name)
        extra = {'via':mod+('.'+tail if tail else '')} if mod else {}
        self.mark(n,'call',name,keywords=[k.arg or '**' for k in n.keywords],
                  positional=len(n.args), **extra)
        for a in [*n.args, *(w.value for w in n.keywords)]:
            if isinstance(a,ast.Constant) and isinstance(a.value,str) and re.fullmatch(r'--[\w-]+',a.value):
                self.mark(n, 'flag', a.value, default=boolean(n))
        for w in n.keywords:
            if boolean(w.value) is not None:
                self.mark(n,'keyword',w.arg)
        self.generic_visit(n)

    def visit_Assign(self, n):
        for t in (n.targets if isinstance(n,ast.Assign) else [n.target]):
            if boolean(n.value) is not None or dotted(getattr(n,'annotation',None))=='bool':
                self.mark(t,'flag',dotted(t),default=boolean(n.value))
            else:
                self.mark(t,'assign',dotted(t))
        self.generic_visit(n)

    visit_AnnAssign = visit_Assign

    def visit_Attribute(self,n):
        if isinstance(n.ctx, ast.Load):
            self.mark(n,'read',dotted(n))
        self.generic_visit(n)


def sources(root, tests):
    if root.is_file():
        yield root
        return
    def fail(e):
        raise e
    for base, dirs, files in os.walk(root, onerror=fail, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d.lower() not in IGNORE
                         and (tests or d.lower() not in TESTS) and not (Path(base)/d).is_symlink())
        for name in sorted(files):
            if name.startswith('.') or not name.endswith(('.py','.pyi')):
                continue
            if not tests and (name.startswith('test_') or name.endswith('_test.py')):
                continue
            p = Path(base)/name
            if not p.is_symlink() and p.is_file():
                yield p


def walk_sources(root, emit, tests=False):
    root=Path(root)
    if root.is_symlink():
        raise ValueError('请给出真实目录或源码文件')
    root=root.resolve(strict=True)
    if not root.is_dir() and not (root.is_file() and root.suffix in ('.py','.pyi')):
        raise ValueError('需要源码目录或 Python 源码文件')
    summary = dict(parsed=0,skipped=[])
    for path in sources(root,tests):
        file=path.relative_to(root).as_posix() if root.is_dir() else path.name
        try:
            if path.stat().st_size>3*1024*1024:
                summary['skipped'].append(dict(file=file,reason='size'))
                continue
            with tokenize.open(path) as stream:
                tree = ast.parse(stream.read(),filename=file)
            Walk(file,emit).visit(tree)
            summary['parsed'] += 1
        except (OSError,UnicodeError,SyntaxError,ValueError,RecursionError,LookupError) as exc:
            summary['skipped'].append(dict(file=file,reason=type(exc).__name__))
    return summary


def matches(name, term):
    return name.casefold()==term.casefold() or name.casefold().endswith('.'+term.casefold())


def scan(root, *, hints=(), provider=None, api=(), limit=8, tests=False):
    if limit<1:
        raise ValueError('limit 必须大于零')
    spec=read_profile(DEFAULT)
    roles={r['role']:dict(r,candidates=[],hits=0) for r in spec['roles']}
    for hint in hints:
        role,sep,symbol=hint.partition('=')
        if not sep or not role.strip() or not symbol.strip():
            raise ValueError('--hint 需要 环节=符号')
        role=role.strip()
        row=roles.setdefault(role,dict(role=role,action='按实际语义核对调用方与参数。',terms=[],candidates=[],hits=0))
        row.setdefault('explicit',[]).append(symbol.strip())
    terms={name:[key(t) for t in r.get('terms',[]) if key(t)] for name,r in roles.items()}
    flags, imports, definitions, callbacks = [], set(), [], []

    def emit(hit):
        sym=hit['symbol']
        short=key(sym.rsplit('.',1)[-1])
        origin=key(hit.get('via','').rsplit('.',1)[-1])
        if hit['kind']=='def' and len(definitions)<limit:
            definitions.append(hit)
        if hit['kind']=='callback' and len(callbacks)<limit:
            callbacks.append(hit)
        if hit['kind']=='flag':
            flags.append(dict(file=hit['file'],line=hit['line'],key=sym,default=hit['default']))
        if hit.get('via'):
            imports.add(hit['via'])
        for name,r in roles.items():
            if r.get('explicit'):
                if hit['kind']=='callback' or not any(matches(s,t) for t in r['explicit'] for s in (sym,hit.get('via',''))):
                    continue
                rank,why=0,'指定符号'
            elif hit['kind']=='callback':
                continue
            elif short in terms[name] or origin in terms[name]:
                rank,why=1,'名称相符'
            elif any(t in short or t in origin for t in terms[name]):
                rank,why=2,'名称含线索'
            else:
                continue
            r['hits']+=1
            rows=r['candidates']
            rows.append(dict(hit,priority=rank,reason=why))
            rows.sort(key=lambda c:(c['priority'],c['kind'] not in ('call','def','flag'),
                                    c['file'].count('/'),c['file'],c['line']))
            del rows[limit:]
    src=walk_sources(root,emit,tests)
    for r in roles.values():
        r['status']='unresolved' if not r['hits'] else ('multiple' if r['hits']>1 else 'candidate')
    provider_info=None
    if api and not provider:
        raise ValueError('--api 需配合 --provider')
    if provider:
        defs=[]
        def collect(hit):
            if hit['kind'] not in ('class','def'):
                return
            if api:
                if not any(matches(hit['symbol'],s) for s in api):
                    return
            elif hit['symbol'].split('.')[-1].startswith('_') and not hit['symbol'].endswith(('__call__','__init__')):
                return
            defs.append(hit)
        provider_info=walk_sources(provider,collect,tests)
        provider_info.update(declarations=defs[:limit] if not api else defs,
                             total=len(defs),missing=[s for s in api if not any(matches(d['symbol'],s) for d in defs)])
    return dict(schema=2,rule_set=spec['feature'], feature=spec['feature'],goal=spec['goal'],**src,
                target_declarations=definitions,callback_sites=callbacks,
                switches=flags,imported_calls=sorted(imports),roles=list(roles.values()),
                provider=provider_info,checks=spec['checks'],evidence='static_candidates_only')


def options(p):
    p.add_argument('root',type=Path,help='目标源码目录或单个 Python 文件')
    p.add_argument('--hint',dest='hints',action='append',default=[],help='环节=符号，同环节的显式符号覆盖模糊搜索，可重复')
    p.add_argument('--provider',type=Path,help='独立的特性实现目录或单个 Python 文件')
    p.add_argument('--api',action='append',default=[],help='限定特性侧导出符号，可重复')
    p.add_argument('--limit',type=int,default=8,help='每个环节最多展示多少个候选')
    p.add_argument('--include-tests',dest='tests',action='store_true',help='同时扫描测试文件')


def has_source(data):
    return bool(data['parsed'] and (data['provider'] is None or data['provider']['parsed']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument('--out',type=Path,help='新的 JSON 文件，默认输出到终端')
    args=vars(p.parse_args())
    out=args.pop('out')
    try:
        data=scan(**args)
        text=json.dumps(data,ensure_ascii=False,indent=2)
        if out:
            with out.open('x', encoding='utf-8') as f:
                f.write(text+'\n')
            for r in data['roles']:
                print(r['role'],r['hits'],'处静态候选' if r['hits'] else '处匹配，需追踪源码')
        else:
            print(text)
    except (ValueError,OSError) as exc:
        p.error(str(exc))
    return 0 if has_source(data) else 1


if __name__=='__main__':
    sys.exit(main())
