// Older workers may omit the image feature flag. Video requires an explicit runtime confirmation.
export function visionInputs(health: Record<string, unknown>) {
  const profile = health.model_capabilities as {
    architecture_family?: string;
    features?: { image_input?: boolean; video_input?: boolean };
  } | undefined;
  const available = health.vision_available === true || health.vision_available === 1;
  const image = available && profile?.features?.image_input !== false;
  const video = health.video_available === true && profile?.features?.video_input === true;
  return {
    image_input: image,
    video_input: video,
    architecture: image || video ? profile?.architecture_family ?? health.model_type : health.model_type,
  };
}
