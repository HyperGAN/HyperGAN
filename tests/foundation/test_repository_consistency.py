"""The repository's docs, packaging metadata and CI agree with each other and with the code.

These read files that only a source checkout has (README, docs, CI workflow,
Dockerfile), so they skip in an extracted sdist.
"""
import ast
import contextlib
import io
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from hypergan.cli import _parser
from hypergan import model_file
from hypergan.provenance import hypergan_source

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not (ROOT / '.github').is_dir(), reason='needs a source checkout, not an sdist')

DOC_FILES = [*(p for p in ('README.md', 'CONTRIBUTING.md', 'tests/README.md') if (ROOT / p).is_file()),
             *sorted(str(p.relative_to(ROOT).as_posix()) for p in (ROOT / 'docs').glob('*.md'))]
SHELL_FENCES = {'', 'sh', 'bash', 'shell', 'console', 'zsh'}
PYTHON_FENCES = {'python', 'py'}
COMMAND = re.compile(r'^(?:[A-Z_][A-Z0-9_]*=\S+\s+)*(?:hypergan|python3? -m hypergan)\s+(.*)$')


def _read(relative):
    return (ROOT / relative).read_text(encoding='utf-8')


def _pyproject():
    return tomllib.loads(_read('pyproject.toml'))


def _shell_blocks(text):
    language, lines = None, []
    for line in text.splitlines():
        fence = re.fullmatch(r'\s*```(\w*)\s*', line)
        if fence and language is None:
            language, lines = fence.group(1), []
        elif line.strip() == '```' and language is not None:
            if language in SHELL_FENCES:
                yield lines
            language = None
        elif language is not None:
            lines.append(line)


def _split_shell_commands(line):
    """Split a shell line on unquoted &&, ||, ;, or | separators without breaking quoted values."""
    parts, buf = [], []
    quote = None
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if quote is None:
            if ch == '\\' and i + 1 < n:
                buf.extend((ch, line[i + 1]))
                i += 2
                continue
            if ch in ("'", '"'):
                quote = ch
                buf.append(ch)
                i += 1
                continue
            if line[i : i + 2] in ('&&', '||'):
                parts.append(''.join(buf))
                buf = []
                i += 2
                continue
            if ch in (';', '|'):
                parts.append(''.join(buf))
                buf = []
                i += 1
                continue
            buf.append(ch)
            i += 1
        elif quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
            i += 1
        else:
            if ch == '\\' and i + 1 < n:
                buf.extend((ch, line[i + 1]))
                i += 2
                continue
            buf.append(ch)
            if ch == '"':
                quote = None
            i += 1
    parts.append(''.join(buf))
    return parts


def _documented_commands():
    for relative in DOC_FILES:
        for lines in _shell_blocks(_read(relative)):
            logical, current = [], ''
            for line in lines:
                if line.rstrip().endswith('\\'):
                    current += line.rstrip()[:-1] + ' '
                    continue
                logical.append(current + line)
                current = ''
            for line in logical:
                line = line.strip().removeprefix('$ ')
                if line.startswith('#'):
                    continue
                for part in _split_shell_commands(line):
                    match = COMMAND.match(part.strip())
                    if match:
                        yield relative, part.strip(), re.sub(r'\s+#.*$', '', match.group(1))


def test_every_documented_hypergan_command_parses():
    """Each `hypergan ...` line in a README or docs shell block parses with the real CLI parser (nothing runs)."""
    parser = _parser()
    commands = list(_documented_commands())
    # The docs hold about 140 commands; a much smaller count means extraction broke.
    assert len(commands) >= 100, len(commands)
    failures = []
    for relative, line, rest in commands:
        stderr = io.StringIO()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                parser.parse_args(shlex.split(rest))
        except SystemExit as exc:
            if exc.code:
                failures.append(f'{relative}: {line}\n    {stderr.getvalue().strip().splitlines()[-1:]}')
    assert not failures, 'documented commands that do not parse:\n' + '\n'.join(failures)


def _python_blocks():
    for relative in DOC_FILES:
        path = ROOT / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding='utf-8')
        language = None
        lines = []
        start_line = 0
        for idx, line in enumerate(text.splitlines(), start=1):
            fence = re.fullmatch(r'\s*```(\w*)\s*', line)
            if fence and language is None:
                language = fence.group(1)
                start_line = idx
                lines = []
            elif line.strip() == '```' and language is not None:
                if language in PYTHON_FENCES:
                    yield relative, start_line, idx, '\n'.join(lines)
                language = None
            elif language is not None:
                lines.append(line)


def test_every_documented_python_block_parses_ast():
    """Verify that every ```python code block across all documentation parses as valid Python AST."""
    blocks = list(_python_blocks())
    assert len(blocks) >= 40, f'Expected at least 40 Python blocks in documentation, found {len(blocks)}'

    failures = []
    for relative, start, end, code in blocks:
        try:
            ast.parse(code)
        except SyntaxError as exc:
            failures.append(f'{relative}:{start}-{end}: SyntaxError: {exc}')

    assert not failures, 'Documented Python code blocks failed AST parse:\n' + '\n'.join(failures)


def test_no_hndl_blocks_erroneously_tagged_as_python():
    """Verify that HNDL DSL blocks are tagged with ```hndl and not ```python."""
    failures = []
    for relative, start, end, code in _python_blocks():
        if re.search(r'\b(pretrained\(\$\{|diff_augment\(x,\s*transforms=)', code):
            if 'import ' not in code and 'def ' not in code:
                failures.append(
                    f'{relative}:{start}-{end}: Contains raw HNDL DSL; must be fenced as ```hndl'
                )

    assert not failures, 'HNDL DSL snippets erroneously tagged as ```python:\n' + '\n'.join(failures)


def test_python_classifiers_match_the_ci_lightweight_matrix_and_readme():
    workflow = _read('.github/workflows/ci.yml')
    lightweight = workflow.split('\n  lightweight:\n', 1)[1].split('\n  reference:\n', 1)[0]
    pairs = re.findall(r'\{os: ([\w-]+), python: "(3\.\d+)"\}', lightweight)
    tested = sorted(version for _, version in pairs)
    assert {os for os, _ in pairs} == {'ubuntu-latest', 'windows-latest', 'macos-latest'}
    assert 'tests/foundation" --import-mode=importlib -m heavy' in lightweight
    project = _pyproject()['project']
    classified = sorted(c.rsplit(' :: ', 1)[1] for c in project['classifiers']
                        if re.fullmatch(r'Programming Language :: Python :: 3\.\d+', c))
    assert classified == tested
    low, high = re.fullmatch(r'>=(3\.\d+),<(3\.\d+)', project['requires-python']).groups()
    minor = lambda version: int(version.split('.')[1])
    assert minor(tested[0]) == minor(low) and minor(tested[-1]) == minor(high) - 1
    assert f'Python {tested[0]}–{tested[-1]}' in _read('README.md')


_DEVELOP_TRACKING_DIRECT_URLS = frozenset({
    'particlegan @ git+https://github.com/HyperGAN/ParticleGAN.git@develop',
})
_DIRECT_URL_RE = re.compile(r'@\s*(?:git\+|[a-zA-Z][a-zA-Z0-9+.-]*://|file:)')


def _is_release_ref() -> bool:
    ref = os.environ.get('GITHUB_REF', '').strip()
    if ref == 'refs/heads/master' or ref.startswith('refs/tags/v'):
        return True
    try:
        branch = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return branch == 'master'
    except (OSError, subprocess.SubprocessError):
        return False


def test_pre_1_0_dependencies_have_an_upper_bound():
    project = _pyproject()['project']
    requirements = list(project['dependencies'])
    for extra in project['optional-dependencies'].values():
        requirements += extra
    unbounded = []
    direct_urls = []
    for requirement in requirements:
        if _DIRECT_URL_RE.search(requirement) or ' @ ' in requirement:
            direct_urls.append(requirement)
            continue
        lower = re.search(r'>=\s*0\.', requirement)
        if lower and '<' not in requirement and '==' not in requirement:
            unbounded.append(requirement)
    assert not unbounded, f'pre-1.0 dependencies need an upper bound: {unbounded}'
    if _is_release_ref():
        assert not direct_urls, f'Release branch/tag forbids PEP 508 direct-URL dependencies: {direct_urls}'
    else:
        unexpected = [req for req in direct_urls if req not in _DEVELOP_TRACKING_DIRECT_URLS]
        assert not unexpected, f'Unexpected PEP 508 direct-URL dependencies: {unexpected}'
    # Ensure the release workflow itself enforces the PyPI direct-URL guard.
    release_yml = _read('.github/workflows/release.yml')
    assert 'direct-URL' in release_yml and 'direct_urls' in release_yml


def test_every_default_test_tier_ships_in_the_sdist_and_is_self_contained():
    manifest = _read('MANIFEST.in')
    assert 'include tests/conftest.py' in manifest
    assert 'include tests/README.md' in manifest
    assert 'recursive-include benchmarks/whitepaper *.toml *.md' in manifest
    for path in _pyproject()['tool']['pytest']['ini_options']['testpaths']:
        assert f'recursive-include {path} *.py' in manifest, path
    for helper in sorted((ROOT / 'tests').glob('*_fixtures.py')):
        assert f'include tests/{helper.name}' in manifest, helper.name
    # Only the e2e suite may import its harness; shared helpers live in tests/*_fixtures.py.
    offenders = []
    for source in sorted((ROOT / 'tests').rglob('*.py')):
        if 'e2e' in source.relative_to(ROOT / 'tests').parts[:1]:
            continue
        for node in ast.walk(ast.parse(source.read_text(encoding='utf-8'))):
            names = [node.module or ''] if isinstance(node, ast.ImportFrom) else (
                [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            if any(re.match(r'(tests\.)?e2e(\.|$)', name) for name in names):
                offenders.append(str(source.relative_to(ROOT)))
    assert not offenders, offenders


def test_init_type_checking_covers_all_public_symbols():
    """Every symbol in hypergan.__all__ is statically bound inside `if TYPE_CHECKING:` in hypergan/__init__.py."""
    import hypergan

    tree = ast.parse(_read('src/hypergan/__init__.py'))
    type_checking_names = set()
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == 'TYPE_CHECKING':
            for stmt in node.body:
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    for alias in stmt.names:
                        type_checking_names.add(alias.asname or alias.name.split('.')[0])
                elif isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            type_checking_names.add(target.id)
    assert set(hypergan.__all__) <= type_checking_names, (
        f'Public symbols missing from TYPE_CHECKING in src/hypergan/__init__.py: '
        f'{sorted(set(hypergan.__all__) - type_checking_names)}'
    )


def test_one_changelog_with_an_unreleased_section_citing_real_constants():
    assert not (ROOT / 'docs' / 'changelog.md').exists(), 'keep the root CHANGELOG.md only'
    root_names = {p.name for p in ROOT.iterdir()}
    assert 'CHANGELOG.md' in root_names and 'changelog.md' not in root_names, 'keep the root CHANGELOG.md only'
    changelog = _read('CHANGELOG.md')
    headings = re.findall(r'^## (.+)$', changelog, re.M)
    assert headings[0] == 'Unreleased', headings[:2]
    sources = '\n'.join(p.read_text(encoding='utf-8') for p in (ROOT / 'src' / 'hypergan').rglob('*.py'))
    for name, value in re.findall(r'`([A-Z][A-Z0-9_]+) = (\d+)`', changelog):
        assert re.search(rf'^{name} = {value}\b', sources, re.M), f'changelog cites {name} = {value}, which the code does not define'


def test_glossary_names_model_file_tables_and_keys_that_exist():
    glossary = _read('GLOSSARY.md')
    section = glossary.split('## 1. Model File', 1)[1].split('\n## ', 1)[0]
    rows = [line for line in section.splitlines() if line.startswith('| **')]
    assert rows
    tables, keys = set(), set()
    for row in rows:
        model_file_column = row.split(' | ')[1]
        for token in re.findall(r'`([^`]+)`', model_file_column):
            table = re.fullmatch(r'\[\[?([a-z_]+)(?:\.[^\]]*)?\]\]?', token)
            if table:
                tables.add(table.group(1))
            for prefix, key in re.findall(r'\b(train|networks\.<name>)\.([a-z_]+)', token):
                keys.add((prefix, key))
    assert {'data', 'prior', 'networks', 'losses', 'train'} <= tables
    assert tables <= model_file.TOP_LEVEL, tables - model_file.TOP_LEVEL
    train_fields = model_file.TRAINING_FIELDS | model_file.OPTIMIZER_FIELDS | model_file.RUN_CADENCE_FIELDS
    for prefix, key in keys:
        allowed = train_fields if prefix == 'train' else model_file.NETWORK_FIELDS
        assert key in allowed, f'GLOSSARY documents {prefix}.{key}, which model files do not accept'


def _markdown_links(relative):
    text = re.sub(r'```.*?```', '', _read(relative), flags=re.S)
    for target in re.findall(r'\]\(([^)\s]+)\)', text):
        if re.match(r'^[a-z]+:', target) or target.startswith('#'):
            continue
        yield target.split('#', 1)[0]


def test_docs_index_links_every_doc_and_repository_links_resolve():
    index = set(_markdown_links('docs/README.md'))
    missing = [p.name for p in sorted((ROOT / 'docs').glob('*.md')) if p.name != 'README.md' and p.name not in index]
    assert not missing, f'docs/README.md does not link: {missing}'
    broken = []
    for relative in [*DOC_FILES, 'GLOSSARY.md', 'SECURITY.md', 'CHANGELOG.md']:
        for target in _markdown_links(relative):
            if not ((ROOT / relative).parent / target).exists():
                broken.append(f'{relative} -> {target}')
    assert not broken, broken


def _dockerfile_runs():
    joined = re.sub(r'\\\n', ' ', _read('Dockerfile'))
    return [line.strip()[4:] for line in joined.splitlines() if line.strip().startswith('RUN ')]


@pytest.mark.skipif(os.name == 'nt' or shutil.which('sh') is None, reason='runs the Dockerfile step with a POSIX shell')
@pytest.mark.parametrize('commit', ['0123456789abcdef0123456789abcdef01234567', ''])
def test_docker_build_records_the_commit_build_argument(tmp_path, commit):
    """.dockerignore drops .git, so the builder stage stamps HYPERGAN_COMMIT for the wheel's provenance."""
    assert '.git' in _read('.dockerignore').split()
    assert re.search(r'^ARG HYPERGAN_COMMIT=', _read('Dockerfile'), re.M)
    (step,) = [run for run in _dockerfile_runs() if 'HYPERGAN_COMMIT' in run]
    package = tmp_path / 'build' / 'src' / 'hypergan'
    package.mkdir(parents=True)
    stub = tmp_path / 'bin' / 'python'
    stub.parent.mkdir()
    # Stand in only for `pip wheel`; let the Dockerfile's `python -c` JSON stamp execute for real.
    stub.write_text(
        f'#!/bin/sh\n'
        f'if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then exit 0; fi\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    env = {**os.environ, 'PATH': f'{stub.parent}{os.pathsep}{os.environ.get("PATH", "")}', 'HYPERGAN_COMMIT': commit}
    subprocess.run(['sh', '-c', step], cwd=package.parent.parent, env=env, check=True, timeout=30)
    source = hypergan_source(package)
    if commit:
        assert source == {'hypergan_commit': commit, 'hypergan_dirty': None, 'hypergan_provenance': 'build'}
    else:
        assert source['hypergan_commit'] is None and source['hypergan_provenance'] == 'unknown'
