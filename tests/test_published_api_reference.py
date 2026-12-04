from copy import deepcopy
import hashlib
import json
from urllib.parse import urlparse

import pytest

from scripts.check_published_api_reference import check_published


@pytest.mark.parametrize('damage', [None, 'old_commit', 'dirty', 'api', 'build_commit', 'bundle'])
def test_live_docs_are_bound_to_the_build_commit(damage):
    commit = 'a' * 40
    reference = {'package_version': '1.0.7', 'api_sha256': 'b' * 64, 'cli': ['train']}
    source = {'version': '1.0.7', 'api_sha256': reference['api_sha256'],
              'source_commit': commit, 'source_dirty': False, 'channel': 'release'}
    bundle = b'compiled website'
    build = {key: source[key] for key in ('api_sha256', 'source_commit', 'source_dirty', 'channel')}
    build.update(package_version='1.0.7', bundle_sha256=hashlib.sha256(bundle).hexdigest())
    published = deepcopy(reference)
    if damage == 'old_commit':
        source['source_commit'] = 'c' * 40  # Identical API is still the wrong commit.
    elif damage == 'dirty':
        source['source_dirty'] = True
    elif damage == 'api':
        published['cli'] = ['old-command']
    elif damage == 'build_commit':
        build['source_commit'] = 'c' * 40
    elif damage == 'bundle':
        bundle = b'old compiled website'
    files = {'/docs/api-source.json': json.dumps(source).encode(),
             '/docs/api-reference.json': json.dumps(published).encode(),
             '/docs/api-build.json': json.dumps(build).encode(), '/assets/site.js': bundle}
    fetch = lambda url: files[urlparse(url).path]
    if damage is None:
        check_published(reference, commit, fetch=fetch)
    else:
        with pytest.raises(ValueError):
            check_published(reference, commit, fetch=fetch)
