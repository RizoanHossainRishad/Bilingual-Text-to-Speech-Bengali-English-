"""Streamlit page for bilingual WAV synthesis through the local API."""
import json
import os

import requests
import streamlit as st

LANGUAGE_NAMES = {'bn': 'Bengali', 'en': 'English'}
API_URL = os.environ.get('VITS_API_URL', 'http://127.0.0.1:8000').rstrip('/')


def speaker_label(speaker):
    try:
        identity = json.loads(speaker)
    except json.JSONDecodeError:
        return speaker
    if isinstance(identity, list) and len(identity) == 3:
        return f'{identity[1]} · {identity[2]}'
    return speaker


def main():
    st.set_page_config(page_title='Bengali and English VITS')
    st.title('Bilingual Speech Synthesis')
    try:
        response = requests.get(f'{API_URL}/metadata', timeout=5)
        response.raise_for_status()
        speakers = response.json()['speakers_by_language']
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
    if not st.button('Generate speech', disabled=not text.strip()):
        return
    try:
        with st.spinner('Generating speech…'):
            response = requests.post(f'{API_URL}/synthesize', timeout=120,
                                     json={'text': text, 'language': language, 'speaker': speaker})
            if response.status_code in (422, 503):
                detail = response.json().get('detail')
                st.error(detail if isinstance(detail, str) else 'Check the text and speaker selection.')
                return
            response.raise_for_status()
    except requests.RequestException:
        st.error('Speech generation failed. Check the API terminal and try again.')
        return
    st.audio(response.content, format='audio/wav')
    st.download_button('Download WAV', data=response.content, file_name='speech.wav', mime='audio/wav')


if __name__ == '__main__':
    main()
