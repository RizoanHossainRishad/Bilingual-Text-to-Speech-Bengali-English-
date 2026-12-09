"""Serve WAV synthesis from a single local VITS checkpoint."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    language: str
    speaker: str


def load_engine():
    from source.core.inference import VitsInference

    run_setting = os.environ.get('VITS_RUN_DIR')
    if not run_setting:
        raise RuntimeError('Set VITS_RUN_DIR to a completed training run or an extracted backup')
    run = Path(run_setting).expanduser().resolve(strict=True)
    filename = os.environ.get('VITS_CHECKPOINT', 'best_model.pth')
    if not filename or Path(filename).name != filename:
        raise ValueError('VITS_CHECKPOINT must be a filename inside the run directory')
    if not (run / filename).resolve(strict=True).is_relative_to(run):
        raise ValueError('The checkpoint must resolve inside the run directory')
    return VitsInference(run, checkpoint=filename, device=os.environ.get('VITS_DEVICE', 'cpu'))


def speakers_by_language(engine):
    result = {language: [] for language in engine.languages}
    for speaker in sorted(engine.speakers):
        try:
            identity = json.loads(speaker)
        except json.JSONDecodeError:
            identity = None
        if (isinstance(identity, list) and len(identity) == 3
                and isinstance(identity[0], str) and identity[0] in result):
            result[identity[0]].append(speaker)
        else:
            for speakers in result.values():
                speakers.append(speaker)
    return result


@asynccontextmanager
async def lifespan(app):
    engine = load_engine()
    app.state.engine = engine
    app.state.speakers = speakers_by_language(engine)
    app.state.synthesis_lock = Lock()
    try:
        yield
    finally:
        del app.state.engine


app = FastAPI(title='Bengali and English VITS', lifespan=lifespan)


@app.get('/health')
def health():
    return {'status': 'ready'}


@app.get('/metadata')
def metadata():
    return {'speakers_by_language': app.state.speakers, 'sample_rate': app.state.engine.rate}


@app.post('/synthesize', response_class=Response, responses={200: {'content': {'audio/wav': {}}}})
def synthesize(request: SynthesisRequest):
    if request.speaker not in app.state.speakers.get(request.language, ()):
        raise HTTPException(422, 'Choose a speaker available for the selected language')
    lock = app.state.synthesis_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(503, 'The model is busy. Try again shortly.')
    try:
        with TemporaryDirectory(prefix='vits-wav-') as work:
            output = Path(work) / 'speech.wav'
            app.state.engine.synthesize(request.text, request.speaker, request.language, output)
            return Response(output.read_bytes(), media_type='audio/wav')
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        lock.release()
