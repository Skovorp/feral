"""Verify getferal.ai documents this exact Feral checkout, including its built JS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def fetch_bytes(url):
    request = Request(url, headers={'User-Agent': 'feral-api-ci', 'Cache-Control': 'no-cache'})
    with urlopen(request, timeout=30) as response:
        return response.read()


def check_published(reference, expected_commit, base_url='https://www.getferal.ai', fetch=fetch_bytes):
    if not re.fullmatch(r'[0-9a-f]{40}', expected_commit):
        raise ValueError('Expected a full Feral commit SHA')

    def get(path):
        return fetch(f'{base_url.rstrip("/")}/{path}?source={expected_commit}')

    source = json.loads(get('docs/api-source.json'))
    if source.get('source_commit') != expected_commit:
        raise ValueError(f"Website documents {source.get('source_commit')}; this build requires {expected_commit}. Deploy matching docs, then rerun this check.")
    if source.get('source_dirty') is not False:
        raise ValueError('Website documentation was generated from uncommitted source changes')
    if source.get('version') != reference['package_version'] or source.get('api_sha256') != reference['api_sha256']:
        raise ValueError('Website source metadata does not match this build’s API')
    published = json.loads(get('docs/api-reference.json'))
    if published != reference:
        raise ValueError('Website API reference differs from this build’s generated reference')
    build = json.loads(get('docs/api-build.json'))
    expected = {'source_commit': expected_commit, 'source_dirty': False,
                'package_version': reference['package_version'], 'api_sha256': reference['api_sha256'],
                'channel': source.get('channel')}
    if any(build.get(key) != value for key, value in expected.items()):
        raise ValueError('Website build metadata does not match this build’s source and API')
    if hashlib.sha256(get('assets/site.js')).hexdigest() != build.get('bundle_sha256'):
        raise ValueError('Deployed JavaScript does not match the website build metadata')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-commit', default=os.environ.get('GITHUB_SHA'))
    parser.add_argument('--base-url', default='https://www.getferal.ai')
    args = parser.parse_args(argv)
    commit = args.expected_commit or subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    reference = json.loads((ROOT / 'docs/api-reference.json').read_text())
    try:
        check_published(reference, commit, args.base_url)
    except (ValueError, OSError) as error:
        print(f'Deployed API check failed: {error}', file=sys.stderr)
        return 1
    print(f"Live website matches Feral {reference['package_version']}, commit {commit}, API {reference['api_sha256']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
