"""Filesystem helpers shared by commands that list a folder of videos."""
import os
import stat


def is_hidden_file(path: str) -> bool:
    """Return True for files that commands listing a video folder should skip.

    Covers dotfiles (macOS ``.DS_Store`` and ``._name.mp4`` AppleDouble sidecars,
    which look like videos by extension) and files carrying the Windows hidden
    attribute (``Thumbs.db``, ``desktop.ini``).
    """
    if os.path.basename(path).startswith('.'):
        return True
    attributes = getattr(os.stat(path), 'st_file_attributes', 0)
    return bool(attributes & stat.FILE_ATTRIBUTE_HIDDEN)
