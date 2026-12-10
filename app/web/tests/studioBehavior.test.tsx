
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { renderMarkdown } from '../features/chat/MessageMarkdown';
import { ModelBrowser } from '../features/models/ModelBrowser';
import { hubApi } from '../shared/api/resources/hub';
import { PanelDeck, PANEL_COLLAPSED_KEY } from '../app/PanelDeck';

vi.mock('../features/settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));

beforeEach(() => { vi.restoreAllMocks(); });

describe('test_assistant_markdown_recovers_fully_escaped_structural_line_breaks', () => {
  it('行为：通过真实消息渲染入口恢复助手列表，关闭修复则保留字面换行', async () => {
    const text = String.raw`Heading\n\n- first\n- second`;
    const view = render(renderMarkdown(text, false, true));
    expect(await screen.findAllByRole('listitem')).toHaveLength(2);
    view.rerender(renderMarkdown(text, false, false));
    await waitFor(() => expect(screen.queryByRole('list')).not.toBeInTheDocument());
    expect(view.container).toHaveTextContent(text);
  });

  it.each([
    JSON.stringify({ text: 'first\n\n- second' }),
    '```js\nconst text = "\\n";\n```',
    String.raw`plain\ntext`,
  ])('行为：修复开关不破坏 JSON、代码或普通文本 %s', async (text) => {
    const view = render(renderMarkdown(text, false, true));
    await waitFor(() => expect(view.container.querySelector('div.rich-text')).not.toBeNull());
    expect(view.container.querySelector('li')).toBeNull();
    expect(view.container.textContent).toContain(text.startsWith('```') ? 'const text = "\\n";' : text);
  });

  it('过渡源码：持久消息仅为助手角色启用修复（非行为）', () => {
    const saved = readFileSync(resolve(import.meta.dirname, '../features/chat/SavedMessageList.tsx'), 'utf8');
    expect(saved).toContain('renderMarkdown(parts.text, false, message.role === "assistant")');
    expect(saved).toContain('renderMarkdown(parts.reasoning, false, message.role === "assistant")');
  });
});

describe('model Hub displays source facts', () => {
  it('shows repository metadata without fabricated memory pressure grades', async () => {
    const model = { provider: 'huggingface' as const, repository: 'Tylogi/Example-TQ', revision: 'main', description: 'Repository description', downloads: 12, likes: 2, tags: ['tq'], files: [{ path: 'model-Q4.tq', url: 'https://huggingface.co/Tylogi/Example-TQ/resolve/main/model-Q4.tq', size: 4096 }] };
    vi.spyOn(hubApi, 'official').mockResolvedValue({ models: [model], fetchedAt: '2026-01-01', errors: [] });
    vi.spyOn(hubApi, 'get').mockResolvedValue(model);
    vi.spyOn(hubApi, 'readme').mockResolvedValue(null);
    const view = render(<MemoryRouter><ModelBrowser tab="official" onTabChange={vi.fn()} onError={vi.fn()} onDownloadCreated={vi.fn()} tr={(_zh, en) => en} /></MemoryRouter>);
    fireEvent.click(await screen.findByRole('button', { name: /Example-TQ.*Hugging Face/ }));
    await screen.findByText('Repository description');
    expect(view.container.querySelector('.memory-pressure-guide')).toBeNull();
    expect(screen.queryByText('3-star recommendation')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Precision and weights')).toBeInTheDocument();
  });
});

describe('test_dashboard_uses_hivellm_style_static_backend_console_components（面板行为补充）', () => {
  it('点击折叠持久化页面和面板组合键，重新挂载恢复且不同页面互不影响', () => {
    const labels = { collapse: 'Collapse panel', expand: 'Expand panel' };
    const view = render(<PanelDeck page="overview" labels={labels}><section key="memory">Memory</section></PanelDeck>);
    fireEvent.click(screen.getByRole('button', { name: 'Collapse panel' }));
    expect(screen.getByRole('button', { name: 'Expand panel' })).toHaveAttribute('aria-expanded', 'false');
    expect(JSON.parse(localStorage.getItem(PANEL_COLLAPSED_KEY)!)).toEqual({ 'overview:memory': true });
    view.unmount();
    const restored = render(<PanelDeck page="overview" labels={labels}><section key="memory">Memory</section></PanelDeck>);
    expect(screen.getByRole('button', { name: 'Expand panel' })).toHaveAttribute('aria-expanded', 'false');
    restored.unmount();
    render(<PanelDeck page="models" labels={labels}><section key="memory">Memory</section></PanelDeck>);
    expect(screen.getByRole('button', { name: 'Collapse panel' })).toHaveAttribute('aria-expanded', 'true');
  });
});
