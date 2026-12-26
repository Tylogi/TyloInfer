import type { ModelCapabilities } from '../../types/contracts/runtime.ts';
import { ServerError } from '../errors.ts';
import type { MediaInputSummary } from './validation.ts';

// Older workers may omit the image feature flag. Video requires an explicit runtime confirmation.
export function visionInputs(
  health: Record<string, unknown>,
  profileKey: 'model_capabilities' | 'decision_capabilities' = 'model_capabilities',
) {
  const profile = health[profileKey] as ModelCapabilities | undefined;
  const available = health.vision_available === true || health.vision_available === 1;
  // A paired worker's top-level availability flags describe only the primary model.
  const decision = profileKey === 'decision_capabilities';
  const image = decision
    ? profile?.features?.image_input === true
    : available && profile?.features?.image_input !== false;
  const video =
    (decision || health.video_available === true) && profile?.features?.video_input === true;
  const interleaved = image && video && profile?.features?.interleaved_vision === true;
  return {
    ...(profile?.media_processor ? { processor: profile.media_processor } : {}),
    image_input: image,
    video_input: video,
    interleaved_vision: interleaved,
    architecture:
      image || video ? (profile?.architecture_family ?? health.model_type) : health.model_type,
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
