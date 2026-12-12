"""Shared VITS model construction and checkpoint loading."""
import torch
from TTS.tts.models.vits import Vits
from TTS.tts.utils.languages import LanguageManager
from TTS.tts.utils.speakers import SpeakerManager
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor


def make_model(config, speaker_ids, language_ids, model_class=Vits):
    # Explicit managers avoid recomputing or remapping IDs on resume/inference.
    sm = SpeakerManager(d_vectors_file_path=config.model_args.d_vector_file)
    sm.name_to_id = speaker_ids
    lm = LanguageManager()
    lm.name_to_id = language_ids
    # Vits.init_multilingual otherwise reloads the path saved on the original machine.
    config.model_args.language_ids_file = None
    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)
    model = model_class(config, ap, tokenizer, sm, lm)
    return model


def load_weights(path, trusted_pickle=False):
    # Only allow legacy pickle loading for a checkpoint whose publisher you trust.
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        if not trusted_pickle:
            raise RuntimeError('Safe checkpoint loading failed. Inspect the publisher, then explicitly opt in to trusted pickle if needed.') from None
        return torch.load(path, map_location='cpu', weights_only=False)
