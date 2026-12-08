import stat
import types

import feral.files as files
from feral.files import is_hidden_file


def test_dotfiles_are_hidden(tmp_path):
    for name in ('.DS_Store', '._clip.mp4', '.cache'):
        (tmp_path / name).write_text('x')
        assert is_hidden_file(str(tmp_path / name))


def test_regular_files_are_not_hidden(tmp_path):
    (tmp_path / 'clip.mp4').write_text('x')
    assert not is_hidden_file(str(tmp_path / 'clip.mp4'))


def test_windows_hidden_attribute(tmp_path, monkeypatch):
    (tmp_path / 'Thumbs.db').write_text('x')
    monkeypatch.setattr(files.os, 'stat',
                        lambda path: types.SimpleNamespace(st_file_attributes=stat.FILE_ATTRIBUTE_HIDDEN))
    assert is_hidden_file(str(tmp_path / 'Thumbs.db'))
