"""Check the new wire adapter without downloading vocoder weights."""
import base64
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np

source = Path(__file__).parents[2] / 'adapters' / 'model_worker.py'
spec = importlib.util.spec_from_file_location('model_worker', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from runtime.minicpmo45_realtime import ExactStreamingMel, _decode_f32

voice = module.VoiceAdapter.__new__(module.VoiceAdapter)
voice.config = {'force_listen_count': 1}
voice.chunks = 0
voice.extractor = SimpleNamespace(extract=lambda values, fixed_floor: np.zeros((80, len(values) // 160), dtype=np.float32))
voice.mel = ExactStreamingMel(voice.extractor)
voice.renderer = SimpleNamespace(n_timesteps=10, push=lambda *args, **kwargs: np.array([0.25, -0.5], dtype=np.float32))
assert voice.input({'type': 'input.append', 'input': {'text': 'hello'}})[0]['input']['force_speak'] is True
encoded = base64.b64encode(np.zeros(16000, dtype='<f4').tobytes()).decode()
frames = voice.input({'type': 'input.append', 'input': {'audio': encoded}})
assert len(frames) == 1
assert frames[0]['input']['force_listen'] is True
assert frames[0]['input']['audio_frames'] == 102
assert len(_decode_f32(frames[0]['input']['audio_features'], maximum_samples=100000)) == 80 * 102
assert voice.input({'type': 'input.append', 'input': {'audio': encoded}})[0]['input']['force_listen'] is False
result = voice.output({'type': 'response.chunk', 'kind': 'audio_tokens', 'audio_tokens': [1, 2]})
assert result[0]['kind'] == 'audio' and 'audio_tokens' not in result[0]
assert result[0]['sample_rate'] == 24000
assert np.array_equal(_decode_f32(result[0]['audio'], maximum_samples=2), np.array([0.25, -0.5]))
for payload in ({'audio_features': 'untrusted file'}, {'text': 'ok', 'max_new_speak_tokens': -1}, {'audio': 'not base64'}):
    try:
        voice.input({'type': 'input.append', 'input': payload})
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid realtime input accepted')
