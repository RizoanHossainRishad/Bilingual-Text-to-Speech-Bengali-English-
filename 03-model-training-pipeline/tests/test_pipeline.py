import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from data_pipeline.pipeline import normalize, BASE_CHARS, decode_audio, prepare, select_samples, RATE


def audio(freq=200, sr=24000, seconds=1, channels=1):
    x = 0.2 * np.sin(2*np.pi*freq*np.arange(int(sr*seconds))/sr)
    if channels > 1:
        x = np.tile(x[:, None], (1, channels))
    stream = io.BytesIO()
    sf.write(stream, x, sr, format='WAV')
    return {'bytes': stream.getvalue(), 'path': None}


def row(lang, freq, sid=42):
    return {'audio': audio(freq), 'normalized_text': 'আমি।' if lang=='bn' else 'Hello!',
            'speaker_id': sid, 'source_dataset': 'source'}


class PipelineTests(unittest.TestCase):
    def test_normalization_and_coverage(self):
        self.assertEqual(normalize('  Hello\n আমি। '), 'Hello আমি।')
        self.assertFalse(set(normalize('ড় 123 ১২৩ English!')) - set(BASE_CHARS))

    def test_audio_resample(self):
        pcm, sr = decode_audio(audio(sr=44100))
        self.assertEqual(sr, 44100)
        self.assertEqual(len(pcm), RATE)
        self.assertEqual(pcm.dtype, np.dtype('int16'))

    def test_bad_audio(self):
        for a in [audio(channels=2), audio(seconds=.1), {'bytes': b'bad'}]:
            with self.assertRaises((ValueError, sf.LibsndfileError)):
                decode_audio(a)

    def test_prepare_namespaces_and_leakage(self):
        sources = {'bn': {'train':[row('bn',200)], 'validation':[row('bn',200),row('bn',201),row('bn',202,99)]},
                   'en': {'train':[row('en',300)], 'validation':[row('en',301)]}}
        with tempfile.TemporaryDirectory() as d:
            manifest = prepare(d, sources, {'test':True})
            train, val = select_samples(manifest,d)
            self.assertEqual(len(train),2)
            self.assertEqual(len(val),2)
            self.assertEqual(len({x['speaker_name'] for x in train}),2)
            self.assertEqual(manifest['report']['rejection_reasons']['duplicate waveform'],1)
            self.assertEqual(manifest['report']['rejection_reasons']['validation-only speaker'],1)
            self.assertTrue(all(Path(x['audio_file']).is_file() for x in train+val))
            self.assertEqual(prepare(d,sources,{'test':True}),manifest)

if __name__ == '__main__':
    unittest.main()
