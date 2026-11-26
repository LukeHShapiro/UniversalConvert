"""Readers that turn a vector file into a Document. One module per format."""


class VectorReadError(Exception):
    """A vector file could not be read. The message is fit to show a user."""
