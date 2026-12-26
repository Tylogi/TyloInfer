import { useEffect, useState } from 'react';
import { ApiAuthenticationControls } from '@shared/features/connections/ApiAuthenticationControls';
import { errorMessage } from '@shared/formatters';
import { useRuntime } from '../../app/RuntimeProvider';
import { getApiBaseUrl, getApiToken, setApiToken } from '../../shared/api/client';
import { runtimeApi, type RuntimeAuthenticationPolicy } from '../../shared/api/resources/runtime';
import { saveStudioCredential } from '../../studio';
import { useSettings } from '../settings/SettingsProvider';

export function ApiAuthenticationPanel() {
  const { tr } = useSettings();
  const { connectionRevision } = useRuntime();
  const [policy, setPolicy] = useState<RuntimeAuthenticationPolicy | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let disposed = false;
    setPolicy(null);
    setError('');
    void runtimeApi
      .authenticationPolicy()
      .then((value) => {
        if (!disposed) setPolicy(value);
      })
      .catch((cause) => {
        if (!disposed) setError(errorMessage(cause, tr));
      });
    return () => {
      disposed = true;
    };
  }, [connectionRevision]);

  async function configure(enabled: boolean, apiKey?: string) {
    const endpoint = getApiBaseUrl();
    const previous = getApiToken();
    setError('');
    const accepted = await runtimeApi.configureAuthenticationPolicy(enabled, apiKey);
    if (endpoint !== getApiBaseUrl() || previous !== getApiToken()) return null;
    const next = accepted.enabled ? (accepted.token ?? apiKey ?? previous) : '';
    setApiToken(next);
    setPolicy({ enabled: accepted.enabled, has_key: accepted.has_key });
    try {
      await saveStudioCredential(next);
    } catch {
      if (endpoint === getApiBaseUrl() && next === getApiToken())
        setError(
          tr(
            '鉴权已生效，但凭据未能保存。请保留密钥以便下次连接。',
            'Authentication changed, but the credential could not be saved. Keep the key for your next connection.',
          ),
        );
    }
    return accepted;
  }

  return (
    <>
      <ApiAuthenticationControls
        key={connectionRevision}
        policy={policy}
        configure={configure}
        tr={tr}
      />
      {error && (
        <p className="server-apply-state" role="alert">
          {error}
        </p>
      )}
    </>
  );
}
