import { MemoryBudgetControlsView } from '@shared/features/connections/MemoryBudgetControlsView';
import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { page } from '../../plugins/client/tests/page-fixtures';
import { ServiceContent } from '../../plugins/client/service-page';
import { SharedPresenters } from '../../plugins/client/shared-presenters';

vi.mock('@shared/features/connections/MemoryBudgetControlsView', () => ({
  MemoryBudgetControlsView: vi.fn(() => null),
}));
vi.mock('@shared/features/connections/PrefixCacheControlsView', () => ({
  PrefixCacheControlsView: () => null,
}));

it('rejects an unknown local memory operation as a Promise', async () => {
  render(
    <SharedPresenters tr={page.tr}>
      <ServiceContent {...page} />
    </SharedPresenters>,
  );
  fireEvent.click(screen.getByRole('tab', { name: 'Cache' }));
  const services = vi.mocked(MemoryBudgetControlsView).mock.calls[0]?.[0].services;
  if (!services) throw new Error('Memory services were not mounted');
  await expect(services.getJob('missing')).rejects.toThrow('Unknown local operation');
});
