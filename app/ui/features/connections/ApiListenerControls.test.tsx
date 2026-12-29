import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ApiListenerControls } from './ApiListenerControls';

it('restores authoritative authentication on a handled failure and reports a retained port', async () => {
  const configure = vi.fn().mockResolvedValue(null);
  const listener = vi.fn().mockResolvedValue(true);
  render(
    <ApiListenerControls
      tr={(_zh, en) => en}
      disabled={false}
      configureAuthentication={configure}
      configureListener={listener}
      value={{
        host: '::1',
        configuredHost: '::1',
        port: 8090,
        configuredPort: 8100,
        openai_base_url: 'http://[::1]:8090/v1',
        authentication: { enabled: true },
      }}
    />,
  );
  const authentication = screen.getByLabelText('Authentication');
  fireEvent.change(authentication, { target: { value: 'none' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply authentication' }));
  await waitFor(() => expect(authentication).toHaveValue('api-key'));
  expect(configure).toHaveBeenCalledWith(false, undefined);
  fireEvent.change(screen.getByLabelText('OpenAI port'), { target: { value: '8090' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(await screen.findByText(/current port is retained/)).toBeVisible();
  expect(listener).toHaveBeenCalledWith(8090);
});
