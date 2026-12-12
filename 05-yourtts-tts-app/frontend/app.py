"""Streamlit page for bilingual WAV synthesis through the local API."""
import json
import os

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


def generate_speech(text, language, speaker, parameters, duration_text):
    if duration_text.strip():
        try:
            parameters['durations'] = [int(value) for value in duration_text.replace(',', ' ').split()]
        except ValueError:
            st.error('Enter whole numbers for token durations, separated by spaces or commas.')
            return None
    try:
        with st.spinner('Generating speech…'):
            response = requests.post(f'{API_URL}/synthesize', timeout=120,
                                     json={'text': text, 'language': language, 'speaker': speaker, **parameters})
            if response.status_code in (422, 503):
                detail = response.json().get('detail')
                if isinstance(detail, list):
                    detail = '\n\n'.join(
                        f"{'.'.join(map(str, item['loc'][1:]))} · {item['msg']}" for item in detail
                    )
                st.error(detail if isinstance(detail, str) else 'Check the text, speaker, and inference settings.')
                return None
            response.raise_for_status()
            return response.content
    except requests.RequestException:
        st.error('Speech generation failed. Check the API terminal and try again.')
        return None


def main():
    st.set_page_config(page_title='Bengali and English YourTTS')
    st.title('Bilingual Speech Synthesis')
    try:
        response = requests.get(f'{API_URL}/metadata', timeout=5)
        response.raise_for_status()
        metadata = response.json()
        speakers = metadata['speakers_by_language']
    except requests.RequestException:
        st.error('The speech API is unavailable. Start FastAPI and reload this page.')
        return

    languages = [lang for lang, names in speakers.items() if names]
    if not languages:
        st.error('The loaded model has no speakers available for synthesis.')
        return
    language = st.selectbox('Language', languages, format_func=lambda lang: LANGUAGE_NAMES.get(lang, lang))
    speaker = st.selectbox('Speaker', speakers[language], format_func=speaker_label)
    text = st.text_area('Text to synthesize', max_chars=1000)
    parameters, duration_text = {}, ''
    if metadata.get('inference_parameters'):
        parameters, duration_text = inference_controls(language, metadata)
    audio_key = f'{language}:audio'
    if st.button('Generate speech', disabled=not text.strip()):
        audio = generate_speech(text, language, speaker, parameters, duration_text)
        if audio is not None:
            st.session_state[audio_key] = audio
    if audio := st.session_state.get(audio_key):
        st.caption('Last generated audio')
        st.audio(audio, format='audio/wav')
        st.download_button('Download WAV', data=audio, file_name='speech.wav', mime='audio/wav', on_click='ignore')


if __name__ == '__main__':
    main()
