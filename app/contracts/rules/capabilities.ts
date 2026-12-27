import type { ModelCapabilities } from '../api/capabilities.ts';
import { ServerError } from '../api/error.ts';
import type { MediaInputSummary } from '../api/media.ts';
import { isRecord, record } from '../api/protocol.ts';

export function isModelCapabilities(value: unknown): value is ModelCapabilities {
  if (!isRecord(value) || !isRecord(value.features)) return false;
  const { features } = value;
  return (
    typeof value.architecture_family === 'string' &&
    typeof value.source === 'string' &&
    (value.media_processor === undefined || typeof value.media_processor === 'string') &&
    [
      'text',
      'image_input',
      'video_input',
      'audio_input',
      'audio_output',
      'full_duplex',
      'mtp',
    ].every((key) => typeof features[key] === 'boolean') &&
    (features.interleaved_vision === undefined || typeof features.interleaved_vision === 'boolean')
  );
}

// Older workers may omit the image feature flag. Video requires an explicit runtime confirmation.
export function visionInputs(
  health: Record<string, unknown>,
  profileKey: 'model_capabilities' | 'decision_capabilities' = 'model_capabilities',
) {
  const profile = record(health[profileKey]);
  const features = record(profile.features);
  const modelType = typeof health.model_type === 'string' ? health.model_type : undefined;
  const available = health.vision_available === true || health.vision_available === 1;
  // A paired worker's top-level availability flags describe only the primary model.
  const decision = profileKey === 'decision_capabilities';
  const image = decision
    ? features.image_input === true
    : available && (features.image_input === undefined || features.image_input === true);
  const video = (decision || health.video_available === true) && features.video_input === true;
  const interleaved = image && video && features.interleaved_vision === true;
  return {
    ...(typeof profile.media_processor === 'string' && profile.media_processor
      ? { processor: profile.media_processor }
      : {}),
    image_input: image,
    video_input: video,
    interleaved_vision: interleaved,
    architecture:
      (image || video) && typeof profile.architecture_family === 'string'
        ? profile.architecture_family
        : modelType,
  };
}

export function mediaInputError(
  summary: MediaInputSummary,
  inputs?: Partial<ModelCapabilities['features']>,
): ServerError | undefined {
  if (summary.videos && (summary.audio || summary.documents))
    return new ServerError(400, 'mixed_video', 'Video can only be combined with text or images');
  if (!inputs) return;
  if (summary.videos && !inputs.video_input)
    return new ServerError(
      422,
      'video_unavailable',
      'The loaded model does not support video input',
    );
  if (summary.images && !inputs.image_input)
    return new ServerError(
      422,
      'image_unavailable',
      'The loaded model does not support image input',
    );
  if (summary.videos && !inputs.interleaved_vision) {
    if (summary.videos > 1)
      return new ServerError(
        400,
        'multiple_videos',
        'Only one video is allowed in the conversation',
      );
    if (summary.images)
      return new ServerError(400, 'mixed_video', 'Video can only be combined with text');
  }
}

export function validateMediaCapabilities(
  summary: MediaInputSummary,
  inputs?: ReturnType<typeof visionInputs>,
) {
  const error = mediaInputError(summary, inputs);
  if (error) throw error;
}
