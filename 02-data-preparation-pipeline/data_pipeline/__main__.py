"""Prepare or audit the dataset selected by config.yml."""
import argparse
import json

from source.config.run_spec import prepare_data
from source.config.settings import DEFAULT_CONFIG, load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    args = parser.parse_args()
    manifest = prepare_data(load_settings(args.config))
    print(json.dumps(manifest['report'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
