"""Generate the website's API contract from argparse and public Python source.

Run with Python 3.11+ and PyYAML. No torch import, GPU, model downloads or jobs.
"""
import argparse
import ast
from copy import deepcopy
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import feral
from feral.cli import build_parser


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def api_hash(reference):
    payload = {key: reference[key] for key in ('schema_version', 'cli', 'python')}
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def cli_reference(parser):
    subparsers = next(action for action in parser._actions
                      if isinstance(action, argparse._SubParsersAction))
    descriptions = {action.dest: action.help for action in subparsers._choices_actions}
    commands = []
    for name, command in subparsers.choices.items():
        # Fixed width makes the generated usage independent of terminal/CI size.
        formatter = argparse.HelpFormatter(command.prog, width=88)
        formatter.add_usage(command.usage, command._actions, command._mutually_exclusive_groups)
        arguments = []
        for action in command._actions:
            if action.help == argparse.SUPPRESS:
                continue
            if not action.help:
                raise ValueError(f'{name}: {action.dest} needs CLI help text')
            arguments.append({
                'names': action.option_strings or [action.dest.upper()],
                'dest': action.dest,
                'required': action.required,
                'default': None if not action.option_strings or action.default == argparse.SUPPRESS
                           else repr(action.default),
                'choices': None if action.choices is None else [str(v) for v in action.choices],
                'type': getattr(action.type, '__name__', 'flag' if action.nargs == 0 else 'str'),
                'nargs': action.nargs,
                'help': formatter._expand_help(action),
            })
        commands.append({'name': name, 'description': descriptions[name],
                         'usage': formatter.format_help().removeprefix('usage: ').strip(),
                         'arguments': arguments})
    return commands


def _named_node(tree, name):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node
    raise ValueError(f'Public symbol {name} has no inspectable source definition')


def python_reference():
    entries = []
    for public_name in feral.__all__:
        module, name = feral._LAZY.get(public_name, ('feral.__init__', public_name))
        path = ROOT.joinpath(*module.split('.')).with_suffix('.py')
        source = path.read_text()
        node = _named_node(ast.parse(source), name)
        description = None
        signature = public_name
        kind = 'data'
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            kind = 'class' if isinstance(node, ast.ClassDef) else 'function'
            description = ast.get_docstring(node)
            definition = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == '__init__'), None) if kind == 'class' else node
            if definition is not None:
                args = deepcopy(definition.args)
                if kind == 'class':
                    (args.posonlyargs or args.args).pop(0)
                signature += '(' + ast.unparse(args) + ')'
                if kind == 'function' and definition.returns is not None:
                    signature += ' -> ' + ast.unparse(definition.returns)
                description = description or ast.get_docstring(definition)
        else:
            lines = source.splitlines()
            comments = []
            index = node.lineno - 2
            while index >= 0 and lines[index].lstrip().startswith('#:'):
                comments.insert(0, lines[index].lstrip()[2:].strip())
                index -= 1
            description = ' '.join(comments)
        if not description:
            raise ValueError(f'{public_name} needs a docstring or a #: data description')
        entries.append({'name': public_name, 'kind': kind, 'signature': signature,
                        'description': description,
                        'source': f'{path.relative_to(ROOT).as_posix()}#L{node.lineno}'})
    return entries


def generate_reference(parser=None):
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    reference = {'schema_version': 1, 'package_version': project['version'],
                 'cli': cli_reference(parser or build_parser()), 'python': python_reference()}
    reference['api_sha256'] = api_hash(reference)
    return reference


def reference_text(reference):
    return json.dumps(reference, indent=2, ensure_ascii=False) + '\n'


def source_provenance(reference, root=ROOT):
    """Stamp the checkout separately: a tracked file cannot contain its own commit ID."""
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()

    return {'schema_version': 1, 'version': reference['package_version'],
            'api_sha256': reference['api_sha256'],
            'source_commit': git('rev-parse', 'HEAD'),
            'source_dirty': bool(git('status', '--porcelain', '--untracked-files=all', '--',
                                     'feral', 'pyproject.toml', 'scripts/generate_api_reference.py'))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/api-reference.json')
    parser.add_argument('--check', action='store_true', help='Fail if the saved reference differs from the current API')
    parser.add_argument('--provenance-output', type=Path,
                        help='Write commit metadata here when generating (default: api-source.json beside the reference)')
    args = parser.parse_args(argv)
    reference = generate_reference()
    expected = reference_text(reference)
    if args.check:
        actual = args.output.read_text() if args.output.exists() else ''
        if actual != expected:
            print('API reference is stale. Run: python scripts/generate_api_reference.py', file=sys.stderr)
            print(''.join(list(difflib.unified_diff(actual.splitlines(True), expected.splitlines(True),
                                                   fromfile='saved reference', tofile='current API'))[:80]), file=sys.stderr)
            return 1
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(expected)
        provenance_path = args.provenance_output or args.output.with_name('api-source.json')
        provenance_path.parent.mkdir(parents=True, exist_ok=True)
        provenance_path.write_text(reference_text(source_provenance(reference)))
    print(f"API reference: {len(reference['cli'])} commands, {len(reference['python'])} Python exports; sha256 {reference['api_sha256']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
