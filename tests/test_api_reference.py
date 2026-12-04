"""Documentation drift must change the fingerprint and fail the CI check."""
import argparse
import subprocess
import sys

import pytest

from feral.cli import build_parser
from scripts.generate_api_reference import ROOT, api_hash, generate_reference, main, reference_text, source_provenance


def test_checked_in_reference_matches_api():
    assert main(['--check']) == 0


@pytest.mark.parametrize('change', ['new_flag', 'removed_flag', 'default', 'choices', 'help', 'signature', 'export'])
def test_api_changes_invalidate_the_reference(change, tmp_path, monkeypatch):
    before = generate_reference()
    saved = tmp_path / 'reference.json'
    saved.write_text(reference_text(before))
    parser = build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices
    train = commands['train']
    if change == 'new_flag':
        train.add_argument('--new-option', help='An example new option')
    elif change == 'removed_flag':
        train._actions[:] = [a for a in train._actions if a.dest != 'checkpoint']
    elif change == 'default':
        next(a for a in commands['infer']._actions if a.dest == 'batch_size').default = 99
    elif change == 'choices':
        next(a for a in train._actions if a.dest == 'mode').choices = ['lite']
    elif change == 'help':
        next(a for a in train._actions if a.dest == 'checkpoint').help = 'Different behavior'
    after = generate_reference(parser)
    if change == 'signature':
        after['python'][1]['signature'] = 'load_default_config(new_argument)'
    elif change == 'export':
        after['python'].pop()
    after['api_sha256'] = api_hash(after)
    assert before['api_sha256'] != after['api_sha256']
    monkeypatch.setattr('scripts.generate_api_reference.generate_reference', lambda: after)
    assert main(['--check', '--output', str(saved)]) == 1


def test_missing_help_fails_instead_of_omitting_the_option():
    parser = build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices
    commands['train'].add_argument('--undocumented')
    with pytest.raises(ValueError, match='needs CLI help'):
        generate_reference(parser)


def test_generator_needs_no_ml_imports():
    code = ('import sys; from scripts.generate_api_reference import generate_reference; '
            'generate_reference(); assert "torch" not in sys.modules; assert "wandb" not in sys.modules')
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)


def test_source_commit_tracks_checkout_and_detects_uncommitted_inputs(tmp_path):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(tmp_path), *args], text=True).strip()

    git('init', '-q')
    (tmp_path / 'feral').mkdir()
    source = tmp_path / 'feral/cli.py'
    source.write_text('# initial source\n')
    git('add', 'feral')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'initial source')
    reference = {'package_version': '1.0.6', 'api_sha256': 'a' * 64}
    clean = source_provenance(reference, tmp_path)
    assert clean['source_commit'] == git('rev-parse', 'HEAD')
    assert clean['source_dirty'] is False
    # Writing generated metadata must not make the source dirty or create a hash loop.
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs/api-source.json').write_text(reference_text(clean))
    assert source_provenance(reference, tmp_path) == clean
    source.write_text('# edited source\n')
    assert source_provenance(reference, tmp_path)['source_dirty'] is True
    git('add', 'feral')
    assert source_provenance(reference, tmp_path)['source_dirty'] is True
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'changed source')
    committed = source_provenance(reference, tmp_path)
    assert committed['source_dirty'] is False
    assert committed['source_commit'] != clean['source_commit']
    (tmp_path / 'feral/new.py').write_text('# untracked source\n')
    assert source_provenance(reference, tmp_path)['source_dirty'] is True
