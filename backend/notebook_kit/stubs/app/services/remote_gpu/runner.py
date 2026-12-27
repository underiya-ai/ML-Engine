"""Stand-in: remote training (Kaggle) runs only on the ML Engine server, never from a downloaded model."""


class RemoteFailed(Exception):
    pass


class RemoteJob:
    def __init__(self, *args, **kwargs):
        raise RemoteFailed("Remote training is only available on the ML Engine server")


def run(*args, **kwargs):
    raise RemoteFailed("Remote training is only available on the ML Engine server")
