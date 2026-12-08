"""CPU-only checks of `run_inference_folder` setup: worker sizing and video listing."""
import inspect

import pytest

import feral.inference_folder as inf


def test_default_is_auto():
    assert inspect.signature(inf.run_inference_folder).parameters['num_workers'].default == -1


def test_invalid_workers_fail_before_loading_checkpoint(monkeypatch):
    def read_checkpoint(path):
        raise AssertionError('checkpoint was read before num_workers was validated')

    monkeypatch.setattr(inf, 'read_checkpoint', read_checkpoint)
    with pytest.raises(ValueError, match='num_workers'):
        inf.run_inference_folder('model.pt', 'videos', num_workers=-2)


def test_auto_resolves_like_training(monkeypatch):
    seen = {}

    def read_checkpoint(path):
        raise RuntimeError('stop after worker resolution')

    def resolve(value):
        seen['value'] = value
        return 3

    monkeypatch.setattr(inf, 'read_checkpoint', read_checkpoint)
    monkeypatch.setattr(inf, 'resolve_num_workers', resolve)
    with pytest.raises(RuntimeError, match='stop after worker resolution'):
        inf.run_inference_folder('model.pt', 'videos')
    assert seen['value'] == -1


def test_find_videos_ignores_hidden_files(tmp_path):
    (tmp_path / 'b.mp4').write_text('x')
    (tmp_path / 'a.mp4').write_text('x')
    (tmp_path / '.DS_Store').write_text('x')
    (tmp_path / '._a.mp4').write_text('x')  # macOS AppleDouble sidecar
    assert inf.find_videos(str(tmp_path)) == ['a.mp4', 'b.mp4']


def test_find_videos_with_only_hidden_files_raises(tmp_path):
    (tmp_path / '._a.mp4').write_text('x')
    with pytest.raises(FileNotFoundError):
        inf.find_videos(str(tmp_path))
