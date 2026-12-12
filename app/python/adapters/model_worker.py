"""Private model preparation and parsing. No HTTP, sessions, jobs or database."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4


class ModelAdapter:
    def __init__(self):
        self.reasoning = None
        self.tools = None
        self.pending_calls = []
        self.native_calls = False
        self.paths = ()
        self.voice = None

    def decode(self, request):
        from tyloinfer.server.runtime.prefix_cache_text import decode_prefix_cache_tokens
        return decode_prefix_cache_tokens(Path(request['model']), request['tokens'])

    def profile(self, request):
        from tyloinfer.formats.assets import MODEL_CONFIG_ASSET
        from tyloinfer.formats.io import open_mmap
        from tyloinfer.server.services.model_memory import cache_profile
        from tyloinfer.server.state.model_weights import jev_weight_memory
        path = Path(request['model'])
        inspection = request.get('inspection', {})
        names = list(inspection.get('tensors', {}))
        supplied = inspection.get('config')
        if isinstance(supplied, dict) and supplied:
            config = supplied
        elif path.is_dir():
            source = path / 'config.json'
            if source.stat().st_size > 4 << 20:
                raise ValueError('Model configuration exceeds 4 MiB')
            config = json.loads(source.read_text(encoding='utf-8'))
        elif path.suffix.lower() == '.gguf':
            return None
        else:
            with open_mmap(path) as store:
                record = store.records.get(MODEL_CONFIG_ASSET)
                if record is not None and record.nbytes > 4 << 20:
                    raise ValueError('Model configuration exceeds 4 MiB')
                config = json.loads(store.read_blob(MODEL_CONFIG_ASSET)) if record else store.header.extra.get('hf_config', {})
                names = list(store.records)
        text = config.get('text_config', config)
        predictor = text.get('mtp_num_hidden_layers', 1) if any(name.startswith(('predictor.block.', 'mtp.')) for name in names) else 0
        result = cache_profile(config, predictor_layers=predictor, cuda=sys.platform != 'darwin')
        if result is None:
            return None
        profile = result.model_dump()
        if inspection.get('structured_decisions'):
            memory = jev_weight_memory(inspection.get('tensors', {}), config,
                trained_readout=not inspection.get('decision_vocabulary_readout', False))
            if memory is not None:
                profile['weight_memory'] = memory
        return profile

    def hardware(self):
        from tyloinfer.server.services.hardware import hardware_identity, memory_topology, gpu_memory_status
        identity = hardware_identity()
        topology = memory_topology()
        live = {item['id']: item for item in gpu_memory_status()}
        return {'cpuName': identity.cpu_name, 'cpuCores': identity.cpu_cores,
            'memoryArchitecture': topology['memory_architecture'],
            'host': {'totalBytes': topology['host_memory_total_bytes'], 'availableBytes': topology['host_memory_available_bytes'],
                'commitLimitBytes': topology['host_commit_limit_bytes'], 'commitAvailableBytes': topology['host_commit_available_bytes']},
            'devices': [{'id': item['id'], 'name': item['name'], 'totalBytes': item['memory_total_bytes'],
                'availableBytes': live.get(item['id'], {}).get('memory_available_bytes'), 'unified': item['unified_memory']}
                for item in topology['gpu_devices']]}

    def runtime(self, request):
        from tyloinfer.server.runtime.native import native_runtime_environment, native_tokenizer_arguments
        model = request['model']
        executable = request['executable']
        backend = request['backend']
        return {
            'arguments': native_tokenizer_arguments(model, backend),
            'environment': native_runtime_environment(executable, backend, base={}, model=model),
        }

    def prepare(self, request):
        from pydantic import TypeAdapter
        from tyloinfer.server.protocol.input_protocols import render_preformatted_prompt
        from tyloinfer.server.protocol.models import ToolDefinition, ToolChoice, ResponseFormat
        from tyloinfer.server.protocol.output_protocols import output_protocol_for_architecture
        architecture = request['architecture']
        messages = request['messages']
        options = request['options']
        template = options.get('template', {})
        thinking = template.get('enable_thinking', True)
        tools = [ToolDefinition.model_validate(tool) for tool in options.get('tools', [])]
        choice = TypeAdapter(ToolChoice).validate_python(options.get('toolChoice', 'auto'))
        result = {}
        if any(isinstance(message.get('content'), list) and any(part.get('type') in {'image_url', 'video_url', 'input_audio'} for part in message['content']) for message in messages):
            from tyloinfer.server.vision import multimodal_processor_for_architecture
            if options.get('enableVision') is False and any(isinstance(message.get('content'), list) and any(part.get('type') in {'image_url', 'video_url'} for part in message['content']) for message in messages):
                raise ValueError('Vision is disabled for this request')
            processor = multimodal_processor_for_architecture(architecture, avfoundation_library=os.environ.get('TYLOINFER_AVFOUNDATION_VIDEO_LIBRARY'))
            if processor is None:
                raise ValueError(f'No media processor for {architecture}')
            prepared = processor.prepare_openai_messages(messages, use_binary_file=True)
            if prepared is not None:
                messages = prepared.messages
                result['media'] = prepared.tensors
                self.paths = prepared.cleanup_paths
        response = options.get('responseFormat')
        prompt = render_preformatted_prompt(architecture, messages, tools=tools, tool_choice=choice,
            response_format=ResponseFormat.model_validate(response) if response else None,
            enable_thinking=thinking, reasoning_effort=template.get('reasoning_effort'), parallel_tool_calls=True)
        if prompt is not None:
            result['prompt'] = prompt
        protocol = output_protocol_for_architecture(architecture)
        self.reasoning = protocol.create_reasoning_parser() if thinking else None
        self.tools = protocol.create_tool_call_parser({tool.function.name: tool.function.parameters for tool in tools}) if tools and choice != 'none' else None
        result['reasoningFormat'] = protocol.reasoning_format
        result['messages'] = messages
        return result

    def transform(self, event):
        if event.get('event') == 'usage':
            return [event]
        complete = event.get('event') == 'complete'
        delta = dict(event.get('delta', {}))
        text = delta.get('content', '')
        reasoning = delta.get('reasoning_content', '')
        if self.reasoning is not None:
            if reasoning:
                self.reasoning = None
            else:
                reasoning, text = self.reasoning.feed(text)
                if complete:
                    tail_reasoning, tail_text = self.reasoning.finish()
                    reasoning += tail_reasoning
                    text += tail_text
                    self.reasoning = None
        if delta.get('tool_calls'):
            self.native_calls = True
        if self.tools is not None:
            text, calls = self.tools.feed(text)
            self.pending_calls.extend(calls)
            if complete:
                tail_text, calls = self.tools.finish()
                text += tail_text
                self.pending_calls.extend(calls)
                self.tools = None
        delta.pop('content', None)
        delta.pop('reasoning_content', None)
        if text:
            delta['content'] = text
        if reasoning:
            delta['reasoning_content'] = reasoning
        if complete and self.pending_calls:
            if not self.native_calls:
                delta['tool_calls'] = [{'index': index, 'id': f'call_{uuid4().hex}', 'type': 'function',
                    'function': {'name': call.name, 'arguments': call.arguments}} for index, call in enumerate(self.pending_calls)]
                event = {**event, 'finish_reason': 'tool_calls'}
            self.pending_calls.clear()
        if complete:
            return ([{'event': 'delta', 'delta': delta}] if delta else []) + [event]
        return [{**event, 'delta': delta}] if delta else []

    def close(self):
        self.voice = None
        for path in self.paths:
            Path(path).unlink(missing_ok=True)
        self.paths = ()


class VoiceAdapter:
    """Numerical audio transforms around the native realtime channel."""

    def __init__(self, request):
        from tyloinfer.runtime.minicpmo45_realtime import MiniCPMOMel, ExactStreamingMel, AppleToken2Wav
        self.assets = Path(request['assets'])
        self.defaults = request.get('status', {}).get('duplex_sampling_defaults', {})
        steps = request.get('status', {}).get('tts_sampling_defaults', {}).get('token2wav_steps', 10)
        if type(steps) is not int or not 1 <= steps <= 50:
            raise ValueError('Invalid Token2Wav step count')
        self.extractor = MiniCPMOMel()
        self.mel = ExactStreamingMel(self.extractor)
        self.renderer = AppleToken2Wav(self.assets / 'assets' / 'token2wav', n_timesteps=steps)
        self.config = None
        self.chunks = 0

    @staticmethod
    def fields(value, allowed):
        if not isinstance(value, dict) or set(value) - set(allowed):
            raise ValueError('Unsupported realtime fields')
        return value

    def input(self, frame):
        from tyloinfer.runtime.minicpmo45_realtime import DEFAULT_DUPLEX_CONFIG, SAMPLE_RATE_IN, _decode_f32, _encode_f32, _audio_step_flags, _session_system_prompt
        kind = frame.get('type')
        if kind == 'session.init':
            self.fields(frame, ('type', 'payload'))
            if self.config is not None:
                raise ValueError('Realtime session is already initialized')
            payload = self.fields(frame.get('payload', {}), ('system_prompt', 'config', 'voice'))
            config = self.fields(payload.get('config', {}), DEFAULT_DUPLEX_CONFIG)
            import math
            for key, value in config.items():
                if key in ('system_prompt', 'decode_mode'):
                    if not isinstance(value, str):
                        raise ValueError(f'{key} must be a string')
                elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f'{key} must be finite')
            self.config = {**DEFAULT_DUPLEX_CONFIG, **self.defaults, **config}
            force = self.config['force_listen_count']
            if type(force) is not int or not 0 <= force <= 60:
                raise ValueError('force_listen_count must be an integer between 0 and 60')
            voice = self.fields(payload.get('voice', {}), ('ref_audio_base64',))
            import soundfile as sf
            if voice.get('ref_audio_base64'):
                waveform = _decode_f32(voice['ref_audio_base64'], maximum_samples=10 * 60 * SAMPLE_RATE_IN)
                prompt = Path(os.environ['TMPDIR']) / 'reference.wav'
                sf.write(prompt, waveform, SAMPLE_RATE_IN)
            else:
                prompt = self.assets / 'assets' / 'system_ref_audio.wav'
                values, rate = sf.read(prompt, dtype='float32', always_2d=True)
                waveform = values.mean(axis=1)
                if rate != SAMPLE_RATE_IN:
                    from scipy.signal import resample_poly
                    waveform = resample_poly(waveform, SAMPLE_RATE_IN, rate)
            features = self.extractor.extract(waveform, fixed_floor=False)
            self.renderer.prepare(prompt)
            return [{'type': kind, 'payload': {'mode': 'full_duplex', 'system_prompt': _session_system_prompt(payload, self.config),
                'config': self.config, 'reference_audio_features': _encode_f32(features), 'reference_audio_frames': int(features.shape[1])}}]
        if kind == 'session.close':
            self.fields(frame, ('type', 'reason'))
            return [frame]
        self.fields(frame, ('type', 'input'))
        if kind != 'input.append' or self.config is None:
            raise ValueError('Initialize the session before appending input')
        source = self.fields(frame.get('input', {}), ('text', 'audio', 'force_listen', 'force_speak', 'max_new_speak_tokens'))
        maximum = source.get('max_new_speak_tokens', 20)
        if type(maximum) is not int or not 1 <= maximum <= 256:
            raise ValueError('max_new_speak_tokens must be between 1 and 256')
        for key in ('force_listen', 'force_speak'):
            if key in source and type(source[key]) is not bool:
                raise ValueError(f'{key} must be boolean')
        result = []
        if 'text' in source:
            text = source['text']
            if not isinstance(text, str) or not text.strip() or len(text) > 65536:
                raise ValueError('text must contain between 1 and 65536 characters')
            result.append({'type': kind, 'input': {'text': text, 'force_speak': True, 'max_new_speak_tokens': maximum}})
        if 'audio' in source:
            audio = _decode_f32(source['audio'], maximum_samples=10 * SAMPLE_RATE_IN)
            # shortcut: retain exact Mel history for 30 minutes; use a calibrated rolling extractor for longer calls.
            if self.mel.history.size + self.mel.pending.size + audio.size > 30 * 60 * SAMPLE_RATE_IN:
                raise ValueError('Reconnect after 30 minutes of audio to release the Mel history')
            for mel, prefix, suffix in self.mel.append(audio):
                listen, speak = _audio_step_flags(source, chunk_index=self.chunks, initial_force_listen_count=self.config['force_listen_count'])
                self.chunks += 1
                result.append({'type': kind, 'input': {'audio_features': _encode_f32(mel), 'audio_frames': int(mel.shape[1]),
                    'audio_prefix_extra_frames': prefix, 'audio_suffix_extra_frames': suffix,
                    'force_listen': listen, 'force_speak': speak, 'max_new_speak_tokens': maximum}})
        if 'text' not in source and 'audio' not in source:
            raise ValueError('input.append requires text or audio')
        return result

    def output(self, event):
        if event.get('type') == 'session.created':
            return [{**event, 'config': self.config, 'token2wav_steps': self.renderer.n_timesteps}]
        if event.get('kind') != 'audio_tokens':
            return [event]
        import time
        from tyloinfer.runtime.minicpmo45_realtime import _encode_f32, SAMPLE_RATE_OUT
        started = time.perf_counter()
        audio = self.renderer.push(event.get('audio_tokens', []), end_of_turn=bool(event.get('end_of_turn')), force_flush=bool(event.get('force_flush')))
        if not audio.size:
            return []
        value = {**event, 'kind': 'audio', 'audio': _encode_f32(audio), 'sample_rate': SAMPLE_RATE_OUT,
            'metrics': {**event.get('metrics', {}), 'token2wav_ms': (time.perf_counter() - started) * 1000}}
        value.pop('audio_tokens', None)
        return [value]


def main():
    adapter = ModelAdapter()
    output = sys.stdout
    try:
        for line in sys.stdin:
            request = json.loads(line)
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    operation = request['op']
                    if operation == 'runtime':
                        value = adapter.runtime(request['input'])
                    elif operation == 'prepare':
                        value = adapter.prepare(request['input'])
                    elif operation == 'transform':
                        value = adapter.transform(request['input'])
                    elif operation == 'decode':
                        value = adapter.decode(request['input'])
                    elif operation == 'profile':
                        value = adapter.profile(request['input'])
                    elif operation == 'analysis':
                        from tyloinfer.tools.model_analysis import analysis
                        value = analysis(request['input']['model'], request['input']['inspection'])
                    elif operation == 'hardware':
                        value = adapter.hardware()
                    elif operation == 'realtime.open':
                        adapter.voice = VoiceAdapter(request['input'])
                        value = None
                    elif operation == 'realtime.input':
                        value = adapter.voice.input(request['input'])
                    elif operation == 'realtime.output':
                        value = adapter.voice.output(request['input'])
                    elif operation == 'close':
                        adapter.close()
                        value = None
                    else:
                        raise ValueError('Unknown model adapter operation')
                result = {'ok': True, 'value': value}
            except Exception as error:
                result = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
            output.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')
            output.flush()
            if request['op'] == 'close':
                break
    finally:
        adapter.close()


if __name__ == '__main__':
    main()
