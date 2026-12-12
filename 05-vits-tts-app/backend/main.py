"""Serve WAV synthesis from a single local VITS checkpoint."""
import json
import logging
import os
import wave
from contextlib import asynccontextmanager, contextmanager
from io import BytesIO
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .scoring import UTMOSv2Scorer

LOG = logging.getLogger(__name__)
MAX_SCORE_WAV_BYTES = 64 * 1024 * 1024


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
    from source.core.inference import VitsInference

    run_setting = os.environ.get('VITS_RUN_DIR')
    if not run_setting:
        raise RuntimeError('Set VITS_RUN_DIR to a completed training run or an extracted backup')
    run = Path(run_setting).expanduser().resolve(strict=True)
    filename = os.environ.get('VITS_CHECKPOINT', 'best_model.pth')
    if not filename or Path(filename).name != filename or PureWindowsPath(filename).name != filename:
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
    app.state.model_lock = Lock()
    app.state.scorer = None
    if os.environ.get('VITS_ENABLE_UTMOSV2') == '1':
        app.state.scorer = UTMOSv2Scorer(os.environ.get('VITS_UTMOSV2_DEVICE', 'cpu'))
    try:
        yield
    finally:
        del app.state.engine
        del app.state.scorer


app = FastAPI(title='VITS Inference', lifespan=lifespan)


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
        'checkpoint': app.state.engine.checkpoint,
        'utmosv2_enabled': app.state.scorer is not None,
    }


@contextmanager
def model_slot():
    # The two models share PyTorch RNG state and may share a CUDA device.
    lock = app.state.model_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(503, 'The model is busy. Try again shortly.')
    try:
        yield
    finally:
        lock.release()


def wav_details(audio: bytes | bytearray) -> tuple[float, int]:
    with wave.open(BytesIO(audio), 'rb') as wav:
        frames, sample_rate = wav.getnframes(), wav.getframerate()
        if frames == 0:
            raise wave.Error('WAV contains no frames')
        wav.setpos(frames - 1)
        if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
            raise wave.Error('WAV is truncated')
    return frames / sample_rate, sample_rate


@app.post('/synthesize', response_class=Response, responses={200: {'content': {'audio/wav': {}}}})
def synthesize(request: SynthesisRequest):
    if request.speaker not in app.state.speakers.get(request.language, ()):
        raise HTTPException(422, 'Choose a speaker available for the selected language')
    engine = app.state.engine
    parameters = request.model_dump(exclude={'text', 'speaker', 'language'}, exclude_unset=True)
    chunk_times = []
    try:
        with model_slot(), TemporaryDirectory(prefix='vits-wav-') as work:
            output = Path(work) / 'speech.wav'
            started = perf_counter()
            engine.synthesize(
                request.text, request.speaker, request.language, output,
                record_model_inference=chunk_times.append, **parameters,
            )
            synthesis_seconds = perf_counter() - started
            audio = output.read_bytes()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    duration, sample_rate = wav_details(audio)
    headers = {
        'X-VITS-Checkpoint': json.dumps(engine.checkpoint, ensure_ascii=True),
        'X-VITS-Synthesis-Seconds': f'{synthesis_seconds:.9f}',
        'X-VITS-Model-Inference-Seconds': f'{sum(chunk_times):.9f}',
        'X-VITS-Audio-Seconds': f'{duration:.9f}',
        'X-VITS-Sample-Rate': str(sample_rate),
        'X-VITS-RTF': f'{synthesis_seconds / duration:.9f}',
    }
    return Response(audio, media_type='audio/wav', headers=headers)


def score_wav(scorer: UTMOSv2Scorer, audio: bytearray) -> dict[str, float]:
    try:
        wav_details(audio)
    except (wave.Error, EOFError) as exc:
        raise HTTPException(422, 'Send a complete PCM WAV') from exc
    with model_slot():
        try:
            return scorer.score(audio)
        except Exception as exc:
            LOG.exception('UTMOSv2 scoring failed')
            raise HTTPException(503, 'UTMOSv2 is unavailable. Check the API terminal and scorer setup.') from exc


@app.post('/score/utmosv2', openapi_extra={
    'requestBody': {'required': True, 'content': {'audio/wav': {'schema': {'type': 'string', 'format': 'binary'}}}},
})
async def score_utmosv2(request: Request) -> dict[str, float]:
    scorer = app.state.scorer
    if scorer is None:
        raise HTTPException(503, 'Enable UTMOSv2 scoring on the backend first')
    if request.headers.get('content-type', '').split(';', 1)[0].strip().lower() != 'audio/wav':
        raise HTTPException(415, 'Send the WAV as audio/wav')
    audio = bytearray()
    async for chunk in request.stream():
        if len(audio) + len(chunk) > MAX_SCORE_WAV_BYTES:
            raise HTTPException(413, 'UTMOSv2 scores WAV files up to 64 MiB')
        audio.extend(chunk)
    return await run_in_threadpool(score_wav, scorer, audio)
