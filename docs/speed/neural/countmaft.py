"""Static MultiAdapter parameter count for the single continuous channel in our input."""

import inspect


def adapter_count():
    from TSB_AD.models import TimeRCD_MAFT as m

    detector = m.MultiAdapter(
        input_c=1, win_size=512, cuda=False, **m.DEFAULT_MULTIADAPTER_TRAIN_HP
    )
    cfg = dict(vars(detector), n_discrete=0, discrete_vocab_sizes=[])
    sig = inspect.signature(m.MultiAdapterCore)
    net = m.MultiAdapterCore(**{k: cfg[k] for k in sig.parameters})
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    print(adapter_count())
