"""Public training cache and isolated builder entry point."""

def __getattr__(name):
    if name == 'JointData':
        from .reader import JointData
        return JointData
    raise AttributeError(name)