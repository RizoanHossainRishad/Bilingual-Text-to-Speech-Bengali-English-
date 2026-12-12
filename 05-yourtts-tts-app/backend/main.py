"""Serve WAV synthesis from a single local YourTTS checkpoint."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field


class InferenceParameters(BaseModel):
    length_scale: float | None = Field(
        None, strict=True, ge=0.25, le=3.0, allow_inf_nan=False,
        description='Higher values make speech slower. Try 1.2 for slower Bengali.',
    )
    inference_noise_scale: float | None = Field(
        None, strict=True, ge=0.0, le=2.0, allow_inf_nan=False,
        description='Variation in the sound of the voice. Zero removes this source of randomness.',
    )
    inference_noise_scale_dp: float | None = Field(
        None, strict=True, ge=0.0, le=2.0, allow_inf_nan=False,
        description='Variation in the predicted rhythm. Zero removes duration sampling noise.',
    )
    max_inference_len: int | None = Field(
        None, strict=True, ge=0, le=8192,
        description='Maximum decoder frames per chunk. Zero removes the cap. A small cap can cut off speech.',
    )
    seed: int | None = Field(
        None, strict=True, ge=0, le=4_294_967_295,
        description='Use the same seed to compare settings on the same checkpoint and device.',
    )
    max_chars: int = Field(
        100, strict=True, ge=1, le=160,
        description='Maximum characters in each independently generated chunk.',
    )
    gap_ms: int = Field(
        120, strict=True, ge=0, le=2000,
        description='Silence in milliseconds between generated chunks.',
    )
    durations: list[Annotated[int, Field(strict=True, ge=0)]] | None = Field(
        None, min_length=1, max_length=512,
        description='Optional nonnegative frame counts, one per token including blanks. Use one chunk.',
    )


class SynthesisRequest(InferenceParameters):
    text: str = Field(min_length=1, max_length=1000)
    language: str
    speaker: str


def load_engine():
    from source.core.inference import YourTTSInference

    run_setting = os.environ.get('YOURTTS_RUN_DIR')
    if not run_setting:
        raise RuntimeError('Set YOURTTS_RUN_DIR to a completed training run or an extracted backup')
    run = Path(run_setting).expanduser().resolve(strict=True)
    filename = os.environ.get('YOURTTS_CHECKPOINT', 'best_model.pth')
    if not filename or Path(filename).name != filename:
        raise ValueError('YOURTTS_CHECKPOINT must be a filename inside the run directory')
    if not (run / filename).resolve(strict=True).is_relative_to(run):
        raise ValueError('The checkpoint must resolve inside the run directory')
    return YourTTSInference(run, checkpoint=filename, device=os.environ.get('YOURTTS_DEVICE', 'cpu'))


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


def inference_metadata(model):
    model_defaults = {
        'length_scale': model.length_scale,
        'inference_noise_scale': model.inference_noise_scale,
        'inference_noise_scale_dp': model.inference_noise_scale_dp,
        'max_inference_len': model.max_inference_len,
    }
    controls = {}
    for name, prop in InferenceParameters.model_json_schema()['properties'].items():
        control = {'default': model_defaults.get(name, prop['default']), 'description': prop['description']}
        schema = next(option for option in prop.get('anyOf', [prop]) if option.get('type') != 'null')
        if 'minimum' in schema:
            control.update(min=schema['minimum'], max=schema['maximum'])
        controls[name] = control
    return controls


@asynccontextmanager
async def lifespan(app):
    engine = load_engine()
    app.state.engine = engine
    app.state.speakers = speakers_by_language(engine)
    app.state.inference_parameters = inference_metadata(engine.model)
    app.state.stochastic_durations = engine.model.args.use_sdp
    app.state.synthesis_lock = Lock()
    try:
        yield
    finally:
        del app.state.engine


app = FastAPI(title='Bengali and English YourTTS', lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    try:
        return await request_validation_exception_handler(request, exc)
    except ValueError:
        # An invalid numeric input can itself be non-finite and fail JSON encoding.
        details = [{key: error[key] for key in ('loc', 'msg', 'type')} for error in exc.errors()]
        return JSONResponse(status_code=422, content={'detail': details})


@app.get('/health')
def health():
    return {'status': 'ready'}


@app.get('/metadata')
def metadata():
    return {
        'speakers_by_language': app.state.speakers,
        'sample_rate': app.state.engine.rate,
        'inference_parameters': app.state.inference_parameters,
        'stochastic_durations': app.state.stochastic_durations,
    }


@app.post('/synthesize', response_class=Response, responses={200: {'content': {'audio/wav': {}}}})
def synthesize(request: SynthesisRequest):
    if request.speaker not in app.state.speakers.get(request.language, ()):
        raise HTTPException(422, 'Choose a speaker available for the selected language')
    lock = app.state.synthesis_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(503, 'The model is busy. Try again shortly.')
    try:
        with TemporaryDirectory(prefix='yourtts-wav-') as work:
            output = Path(work) / 'speech.wav'
            parameters = request.model_dump(exclude={'text', 'speaker', 'language'}, exclude_unset=True)
            app.state.engine.synthesize(request.text, request.speaker, request.language, output, **parameters)
            return Response(output.read_bytes(), media_type='audio/wav')
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        lock.release()
