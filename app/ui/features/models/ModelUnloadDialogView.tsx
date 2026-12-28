import { Switch } from '../../primitives/Switch';
import { useSharedDisplay } from '../../primitives/presentation';
import type { FormEvent, ReactNode, RefObject } from 'react';
import { ModelMonogram } from '../../primitives/display';

interface ModelUnloadDialogViewProps {
  model: string;
  force: boolean;
  onForceChange: (value: boolean) => void;
  disabled: boolean;
  pending: boolean;
  onClose: () => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void | Promise<void>;
  triggerRef: RefObject<HTMLElement | null>;
  tr: (zh: string, en: string) => string;
  children?: ReactNode;
}

export function ModelUnloadDialogView({
  model,
  force,
  onForceChange,
  disabled,
  pending,
  onClose,
  onSubmit,
  triggerRef,
  tr,
  children,
}: ModelUnloadDialogViewProps) {
  const { Dialog } = useSharedDisplay();
  return (
    <Dialog
      open
      title={tr('确认卸载模型', 'Confirm model unload')}
      closeLabel={tr('关闭', 'Close')}
      className="model-unload-dialog"
      returnFocusRef={triggerRef}
      onOpenChange={(open) => {
        if (!open && !pending) onClose();
      }}
    >
      <form
        aria-label={tr('确认卸载模型', 'Confirm model unload')}
        onSubmit={(event) => void onSubmit(event)}
      >
        <div className="model-unload-content">
          <div className="model-unload-identity">
            <ModelMonogram name={model} state="ready" />
            <div>
              <strong>{model}</strong>
              <small>
                {tr(
                  '释放模型占用，保留本地模型文件。',
                  'Release model resources and keep local model files.',
                )}
              </small>
            </div>
          </div>
          <div className="model-unload-force">
            <div>
              <strong>{tr('强制卸载', 'Force unload')}</strong>
              <small>
                {tr(
                  '中断运行中的请求，然后释放模型。',
                  'Interrupt active requests, then release the model.',
                )}
              </small>
            </div>
            <Switch
              checked={force}
              onCheckedChange={onForceChange}
              label={tr('强制卸载', 'Force unload')}
              disabled={disabled}
            />
          </div>
          {children}
        </div>
        <footer>
          <button type="button" disabled={pending} onClick={onClose}>
            {tr('取消', 'Cancel')}
          </button>
          <button type="submit" className={force ? 'danger' : 'primary'} disabled={disabled}>
            {tr('卸载', 'Unload')}
          </button>
        </footer>
      </form>
    </Dialog>
  );
}
