import chat from '../features/chat/chat.css?inline';
import overrides from '../styles/overrides.css?inline';
import selects from '@ui/styles/selects.css?inline';
import { expect, it } from 'vitest';

it('keeps chat mode and reasoning selects the same height as toolbar buttons', () => {
  const style = document.createElement('style');
  style.textContent = [chat, overrides, selects].join('\n');
  const toolbar = document.createElement('div');
  toolbar.className = 'composer-toolbar';
  const button = document.createElement('button');
  toolbar.append(button);
  for (const text of ['文本', '半双工', '全双工', 'Full duplex', 'Standard']) {
    const select = document.createElement('select');
    select.add(new Option(text, text));
    toolbar.append(select);
  }
  const reasoning = document.createElement('label');
  reasoning.className = 'composer-reasoning-control';
  const reasoningSelect = document.createElement('select');
  reasoningSelect.add(new Option('High', 'high'));
  reasoning.append(reasoningSelect);
  toolbar.append(reasoning);
  document.head.append(style);
  document.body.append(toolbar);
  try {
    const buttonHeight = getComputedStyle(button).height;
    expect(buttonHeight).toBe('31px');
    expect(getComputedStyle(reasoning).height).toBe(buttonHeight);
    expect(getComputedStyle(reasoning).borderRadius).toBe('8px');
    for (const select of toolbar.querySelectorAll(':scope > select')) {
      const computed = getComputedStyle(select);
      expect(computed.height).toBe(buttonHeight);
      expect(computed.minHeight).toBe(buttonHeight);
      expect(computed.paddingTop).toBe('0px');
      expect(computed.paddingBottom).toBe('0px');
      expect(computed.paddingRight).toBe('25px');
      expect(computed.borderRadius).toBe('8px');
      expect(computed.fontSize).toBe('11px');
    }
  } finally {
    toolbar.remove();
    style.remove();
  }
});
