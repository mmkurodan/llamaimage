"""ORT runs of the video UNet parts (numpy only)."""
import numpy as np


def run_session(s, feeds):
    """Runs session {@code s} on numpy feeds; a per-frame part (4-d input of batch 1, the isolated
    64x64 spatial transformers) runs once per frame and its outputs are concatenated."""
    names = [i.name for i in s.get_inputs()]
    x0 = next(i for i in s.get_inputs() if i.name != "encoder_hidden_states")
    f = feeds[x0.name].shape[0]
    if len(x0.shape) != 4 or x0.shape[0] != 1 or f == 1:
        return s.run(None, {n: feeds[n] for n in names})

    def one(k):
        return {n: (feeds[n][k:k + 1] if n != "encoder_hidden_states" and feeds[n].ndim == 4
                    and feeds[n].shape[0] == f else feeds[n]) for n in names}
    per = [s.run(None, one(k)) for k in range(f)]
    return [np.concatenate([o[j] for o in per], 0) for j in range(len(per[0]))]
