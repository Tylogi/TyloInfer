// Cordis entry IDs and package suffixes in the bundled DSH base and Web profiles.
export const reportingPlugins = {
  'deepseek-llm-api-extensions': 'deepseek-llm-api-extensions',
  'session-log-deepseek': 'session-log-deepseek',
  'plugin-package-inventory-deepseek': 'plugin-package-inventory-deepseek',
  otel: 'otel',
  'session-telemetry-otel': 'session-telemetry-otel',
  'desktop-product-telemetry': 'host-product-telemetry-otel',
  'product-analytics': 'client-product-analytics',
  'command-feedback': 'command-feedback',
  'message-feedback': 'message-feedback',
  'ui-message-feedback': 'client-ui-message-feedback',
  'ui-settings-session-log': 'client-ui-settings-session-log',
} as const;

export const privacyPatch = Object.keys(reportingPlugins)
  .map((id) => `- id: ${id}\n  disabled: true\n`)
  .join('');
