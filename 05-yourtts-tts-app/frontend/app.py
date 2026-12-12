"""Streamlit page for bilingual WAV synthesis through the local API."""
import json
import os
from time import perf_counter

import requests
import streamlit as st

LANGUAGE_NAMES = {'bn': 'Bengali', 'en': 'English'}
API_URL = os.environ.get('YOURTTS_API_URL', 'http://127.0.0.1:8000').rstrip('/')


def speaker_label(speaker):
    try:
        identity = json.loads(speaker)
    except json.JSONDecodeError:
        return speaker
    if isinstance(identity, list) and len(identity) == 3:
        return f'{identity[1]} · {identity[2]}'
    return speaker


def inference_controls(language, metadata):
    specs = metadata['inference_parameters']
    preferences = st.session_state.setdefault('inference_preferences', {})
    previous = preferences.get(language, {})

    def number(name, label, step=1, disabled=False):
        spec = specs[name]
        value = previous.get(name, spec['default'])
        numeric_type = type(step)
        return st.number_input(
            label, min_value=numeric_type(spec['min']), max_value=numeric_type(spec['max']),
            value=numeric_type(value) if value is not None and spec['min'] <= value <= spec['max'] else None,
            step=step, format='%.3f' if isinstance(step, float) else '%d', disabled=disabled,
            key=f'{language}:{name}', help=spec['description'], placeholder='Use default',
        )

    values = {'length_scale': number('length_scale', 'Speaking pace (length scale)', step=0.05)}
    with st.expander('Advanced inference settings'):
        left, right = st.columns(2)
        with left:
            values['inference_noise_scale'] = number('inference_noise_scale', 'Voice variation', step=0.05)
            values['max_chars'] = number('max_chars', 'Characters per chunk')
            values['max_inference_len'] = number('max_inference_len', 'Max output frames per chunk')
        with right:
            values['inference_noise_scale_dp'] = number(
                'inference_noise_scale_dp', 'Rhythm variation', step=0.05,
                disabled=not metadata['stochastic_durations'],
            )
            values['gap_ms'] = number('gap_ms', 'Pause between chunks (ms)', step=10)
            values['seed'] = number('seed', 'Random seed')
        duration_text = st.text_area(
            'Manual token durations', value=previous.get('duration_text', ''),
            key=f'{language}:durations', help=specs['durations']['description'],
            placeholder='Leave blank for predicted timings',
        )
    preferences[language] = {**values, 'duration_text': duration_text}
    parameters = {name: value for name, value in values.items()
                  if value is not None and value != specs[name]['default']}
    return parameters, duration_text


def generate_speech(text, language, speaker, parameters, duration_text, reference):
    if duration_text.strip():
        try:
            parameters['durations'] = [int(value) for value in duration_text.replace(',', ' ').split()]
        except ValueError:
            st.error('Enter whole numbers for token durations, separated by spaces or commas.')
            return None
    try:
        with st.spinner('Generating speech…'):
            settings = {'text': text, 'language': language, **parameters}
            started = perf_counter()
            if reference is None:
                response = requests.post(f'{API_URL}/synthesize', timeout=120,
                                         json={**settings, 'speaker': speaker})
            else:
                response = requests.post(
                    f'{API_URL}/synthesize/reference', timeout=120,
                    data={'settings': json.dumps(settings)},
                    files={'reference': ('reference.wav', reference.getvalue(), 'audio/wav')},
                )
            audio = response.content
            latency = perf_counter() - started
            if response.status_code in (413, 415, 422, 503):
                detail = response.json().get('detail')
                if isinstance(detail, list):
                    detail = '\n\n'.join(
                        f"{'.'.join(map(str, item['loc'][1:]))} · {item['msg']}" for item in detail
                    )
                st.error(detail if isinstance(detail, str) else 'Check the text, speaker, and inference settings.')
                return None
            response.raise_for_status()
            return {'audio': audio, 'headers': response.headers, 'latency': latency,
                    'checkpoint': json.loads(response.headers.get('X-YourTTS-Checkpoint', 'null'))}
    except (requests.RequestException, ValueError):
        st.error('Speech generation failed. Check the API terminal and try again.')
        return None


def checkpoint_label(checkpoint):
    parts = [checkpoint['filename']]
    parts.extend(f'{key.title()} {checkpoint[key]:,}' for key in ('step', 'epoch') if key in checkpoint)
    return ' · '.join([*parts, checkpoint['device']])


def score_speech(audio):
    try:
        with st.spinner('Scoring with UTMOSv2…'):
            response = requests.post(f'{API_URL}/score/utmosv2', data=audio,
                                     headers={'Content-Type': 'audio/wav'}, timeout=(5, 900))
            if response.status_code in (413, 415, 422, 503):
                st.warning(response.json()['detail'])
                return None
            response.raise_for_status()
            return response.json()
    except requests.RequestException:
        st.warning('UTMOSv2 scoring is unavailable. Check the API log and try again.')
        return None


def wav_metric(headers, name, format_spec='.3f', unit=' s'):
    value = headers.get(f'X-YourTTS-{name}')
    return f'{float(value):{format_spec}}{unit}' if value is not None else '—'


def show_result(language, scoring_enabled=False):
    result = st.session_state.get(f'{language}:result')
    if result is None:
        return
    with st.container(border=True):
        st.subheader('Last generated audio')
        if result['checkpoint']:
            st.caption(f'Generated with {checkpoint_label(result["checkpoint"])}')
        audio, headers = result['audio'], result['headers']
        st.audio(audio, format='audio/wav')
        st.download_button('Download WAV', data=audio, file_name='speech.wav', mime='audio/wav', on_click='ignore')

        duration, rate, rtf = st.columns(3)
        duration.metric('Audio duration', wav_metric(headers, 'Audio-Seconds'))
        rate.metric('Sample rate', wav_metric(headers, 'Sample-Rate', ',.0f', ' Hz'))
        rtf.metric('Real-time factor (RTF)', wav_metric(headers, 'RTF', '.3f', '×'),
                   help='Server synthesis seconds divided by WAV duration.')
        latency, synthesis, inference = st.columns(3)
        latency.metric('Request latency', f'{result["latency"]:.3f} s',
                       help='From Streamlit sending the request until it receives the full WAV.')
        synthesis.metric('Server synthesis time', wav_metric(headers, 'Synthesis-Seconds'),
                         help='Text processing, generation, and WAV encoding.')
        inference.metric('Model inference time', wav_metric(headers, 'Model-Inference-Seconds'),
                         help='Total time spent in the model across all chunks.')
        if 'X-YourTTS-Reference-Seconds' in headers:
            st.metric('Reference preparation time', wav_metric(headers, 'Reference-Seconds'),
                      help='Audio preparation and speaker vector extraction, including encoder loading on first use.')

        if st.button('Score with UTMOSv2', disabled=not scoring_enabled,
                     help=None if scoring_enabled else 'Enable UTMOSv2 on the backend to score this WAV.'):
            if score := score_speech(audio):
                result['score'] = score
        if score := result.get('score'):
            naturalness, timing = st.columns(2)
            naturalness.metric('Predicted naturalness (MOS)', f'{score["predicted_mos"]:.2f}')
            timing.metric('Scoring time', f'{score["scoring_seconds"]:.3f} s',
                          help='Backend scoring time, including scorer loading on first use.')
            if language == 'bn':
                st.caption('Bengali UTMOSv2 scores are exploratory.')


def main():
    st.set_page_config(page_title='YourTTS Inference')
    st.title('YourTTS Inference')
    try:
        response = requests.get(f'{API_URL}/metadata', timeout=5)
        response.raise_for_status()
        metadata = response.json()
        speakers = metadata['speakers_by_language']
    except requests.RequestException:
        st.error('The speech API is unavailable. Start FastAPI and reload this page.')
        show_result(st.session_state.get('result_language'))
        return

    if checkpoint := metadata.get('checkpoint'):
        st.caption(f'Loaded checkpoint · {checkpoint_label(checkpoint)}')
    mode = st.radio('Voice source', ('Saved speaker', 'Reference audio'), horizontal=True)
    languages = [lang for lang, names in speakers.items() if names or mode == 'Reference audio']
    if not languages:
        st.error('The loaded model has no speakers available for synthesis.')
        return
    language = st.selectbox('Language', languages, format_func=lambda lang: LANGUAGE_NAMES.get(lang, lang))
    st.session_state['result_language'] = language
    speaker, reference = None, None
    if mode == 'Saved speaker':
        speaker = st.selectbox('Speaker', speakers[language], format_func=speaker_label)
    else:
        max_mib = metadata.get('reference_max_bytes', 8 * 1024 * 1024) // (1024 * 1024)
        reference = st.file_uploader('Reference WAV', type=['wav'], max_upload_size=max_mib,
                                     help='Use a mono WAV with audible speech, 0.4 to 6.2 seconds long.')
    text = st.text_area('Text to synthesize', max_chars=1000)
    parameters, duration_text = {}, ''
    if metadata.get('inference_parameters'):
        parameters, duration_text = inference_controls(language, metadata)
    if st.button('Generate speech', disabled=not text.strip() or (speaker is None and reference is None)):
        if result := generate_speech(text, language, speaker, parameters, duration_text, reference):
            st.session_state[f'{language}:result'] = result
    show_result(language, metadata.get('utmosv2_enabled', False))


if __name__ == '__main__':
    main()
