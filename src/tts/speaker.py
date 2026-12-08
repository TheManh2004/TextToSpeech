import numpy as np
import torch


class SpeakerEncoder:
    """x-vector speaker embeddings (512-d) from SpeechBrain, as SpeechT5 expects."""

    def __init__(self, source: str, savedir, device: str = "cpu"):
        from speechbrain.inference.speaker import EncoderClassifier

        kwargs = dict(source=source, savedir=str(savedir), run_opts={"device": device})
        try:  # Windows: copy files instead of symlinking (symlinks need admin rights)
            from speechbrain.utils.fetching import LocalStrategy

            kwargs["local_strategy"] = LocalStrategy.COPY
        except ImportError:
            pass
        self.device = device
        self.model = EncoderClassifier.from_hparams(**kwargs)

    @torch.no_grad()
    def __call__(self, wav: np.ndarray) -> np.ndarray:
        t = torch.tensor(wav, dtype=torch.float32, device=self.device).unsqueeze(0)
        e = self.model.encode_batch(t)
        e = torch.nn.functional.normalize(e, dim=2)
        return e.squeeze().cpu().numpy().astype(np.float32)
