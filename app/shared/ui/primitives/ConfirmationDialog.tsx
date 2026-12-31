import React from 'react';
import type { DialogProps } from '@ui/primitives/Dialog';
import { useSharedDisplay, type Translate } from '@ui/primitives/presentation';

interface ConfirmationProps extends Omit<DialogProps, 'onOpenChange' | 'closeLabel' | 'children'> {
  children?: React.ReactNode;
  tr: Translate;
  confirmLabel: string;
  onCancel: () => void;
  onConfirm: () => void | Promise<void>;
  disabled?: boolean;
  danger?: boolean;
}

export function ConfirmationDialog({
  open,
  title,
  description,
  confirmLabel,
  tr,
  onCancel,
  onConfirm,
  disabled,
  danger,
  children,
  returnFocusRef,
}: ConfirmationProps) {
  const { Dialog } = useSharedDisplay();
  const cancel = React.useRef<HTMLButtonElement>(null);
  return (
    <Dialog
      open={open}
      title={title}
      description={description}
      closeLabel={tr('关闭', 'Close')}
      className="tylo-action-dialog"
      returnFocusRef={returnFocusRef}
      initialFocusRef={cancel}
      onOpenChange={(value) => {
        if (!value) onCancel();
      }}
    >
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (!disabled) void onConfirm();
        }}
      >
        {children && <div className="tylo-action-body">{children}</div>}
        <footer>
          <button ref={cancel} type="button" onClick={onCancel}>
            {tr('取消', 'Cancel')}
          </button>
          <button type="submit" className={danger ? 'danger' : 'primary'} disabled={disabled}>
            {confirmLabel}
          </button>
        </footer>
      </form>
    </Dialog>
  );
}
