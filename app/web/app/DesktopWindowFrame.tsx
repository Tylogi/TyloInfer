import type { ChildrenProps } from '@ui/primitives/presentation';
import { useEffect, useState } from 'react';
import { CopySimpleIcon } from '@phosphor-icons/react/CopySimple';
import { MinusIcon } from '@phosphor-icons/react/Minus';
import { SquareIcon } from '@phosphor-icons/react/Square';
import { XIcon } from '@phosphor-icons/react/X';
import { useSettings } from '../features/settings/SettingsProvider';
import { studioCustomTitlebar, studioWindowControls } from '../platform/studio';
import tyloInferMark from '@ui/assets/tylogi-ai-lab-mark.svg';
import './desktop-window.css';

export function DesktopWindowFrame({ children }: ChildrenProps) {
  const { tr, settings } = useSettings();
  const [enabled, setEnabled] = useState(false);
  const [maximized, setMaximized] = useState(false);
  const [focused, setFocused] = useState(true);
  const bridge = studioWindowControls();

  useEffect(() => {
    if (!bridge) return;
    let disposed = false;
    let stopMaximized: (() => void) | undefined;
    const focus = () => {
      setFocused(true);
    };
    const blur = () => {
      setFocused(false);
    };
    void (async () => {
      if (!(await studioCustomTitlebar()) || disposed) return;
      setEnabled(true);
      setFocused(document.hasFocus());
      window.addEventListener('focus', focus);
      window.addEventListener('blur', blur);
      stopMaximized = bridge.onWindowMaximizedChanged(setMaximized);
      const value = await bridge.windowIsMaximized();
      if (!disposed) setMaximized(value);
    })().catch(console.error);
    return () => {
      disposed = true;
      window.removeEventListener('focus', focus);
      window.removeEventListener('blur', blur);
      stopMaximized?.();
    };
  }, [bridge]);

  useEffect(() => {
    if (enabled && bridge) {
      void bridge.windowSetTheme(settings.theme).catch(console.error);
    }
  }, [bridge, enabled, settings.theme]);

  async function toggleMaximize() {
    if (!bridge) return;
    await bridge.windowToggleMaximize();
    setMaximized(await bridge.windowIsMaximized());
  }

  const maximizeLabel = maximized ? tr('还原窗口', 'Restore window') : tr('最大化', 'Maximize');
  return (
    <div
      className={enabled ? 'desktop-window' : 'desktop-window-browser'}
      data-window-focused={focused}
    >
      {enabled && bridge && (
        <header
          key="titlebar"
          className="desktop-titlebar"
          aria-label={tr('窗口标题栏', 'Window title bar')}
        >
          <div className="desktop-titlebar-drag">
            <img src={tyloInferMark} alt="" draggable={false} />
            <span>TyloInfer</span>
          </div>
          <div className="desktop-window-controls">
            <button
              type="button"
              aria-label={tr('最小化', 'Minimize')}
              title={tr('最小化', 'Minimize')}
              onClick={() => {
                void bridge.windowMinimize().catch(console.error);
              }}
            >
              <MinusIcon size={15} aria-hidden="true" />
            </button>
            <button
              type="button"
              aria-label={maximizeLabel}
              title={maximizeLabel}
              onClick={() => {
                void toggleMaximize().catch(console.error);
              }}
            >
              {maximized ? (
                <CopySimpleIcon size={13} aria-hidden="true" />
              ) : (
                <SquareIcon size={13} aria-hidden="true" />
              )}
            </button>
            <button
              type="button"
              className="desktop-window-close"
              aria-label={tr('关闭窗口', 'Close window')}
              title={tr('关闭窗口', 'Close window')}
              onClick={() => {
                void bridge.windowClose().catch(console.error);
              }}
            >
              <XIcon size={15} aria-hidden="true" />
            </button>
          </div>
        </header>
      )}
      <div key="content" className="desktop-window-content">
        {children}
      </div>
    </div>
  );
}
