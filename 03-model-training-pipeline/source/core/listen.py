"""Synthesize both languages from a saved YourTTS run."""
import argparse
from pathlib import Path

from data_pipeline.pipeline import read_json
from source.core.inference import YourTTSInference

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--checkpoint', default='best_model.pth')
    args = parser.parse_args()
    model = YourTTSInference(args.run, args.checkpoint, device='cpu')
    for text, speaker, _, language in read_json(args.run/'config.json')['test_sentences']:
        path = model.synthesize(text, speaker, language, args.run/f'{language}.wav', seed=42)
        print(path)

if __name__ == '__main__':
    main()
