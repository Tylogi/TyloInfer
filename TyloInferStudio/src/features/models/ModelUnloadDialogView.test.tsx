import { createRef, useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { ModelUnloadDialogView } from './ModelUnloadDialogView';

afterEach(() => vi.unstubAllGlobals());

it('interrupts requests only when force is explicitly selected', () => {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });
  const submit = vi.fn();
  function Dialog() {
    const [force, setForce] = useState(false);
    return <ModelUnloadDialogView model="Model" force={force} onForceChange={setForce}
      disabled={false} pending={false} onClose={() => {}} triggerRef={createRef()} tr={(_zh, en) => en}
      onSubmit={event => { event.preventDefault(); submit(force); }} />;
  }
  render(<Dialog />);
  fireEvent.click(screen.getByRole('button', { name: 'Unload' }));
  expect(submit).toHaveBeenLastCalledWith(false);
  fireEvent.click(screen.getByRole('switch', { name: 'Force unload' }));
  fireEvent.click(screen.getByRole('button', { name: 'Unload' }));
  expect(submit).toHaveBeenLastCalledWith(true);
});
