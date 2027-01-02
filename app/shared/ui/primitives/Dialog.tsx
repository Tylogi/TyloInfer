import * as DialogPrimitive from '@radix-ui/react-dialog';
import { XIcon } from '@phosphor-icons/react/X';
import { useRef, type ReactNode, type RefObject } from 'react';

export interface DialogProps {
  open: boolean;

  onOpenChange: (open: boolean) => void;
  title: string;
  description?: string;
  closeLabel: string;
  className?: string;
  children: ReactNode;

  initialFocusRef?: RefObject<HTMLElement | null>;
  returnFocusRef?: RefObject<HTMLElement | null>;
}

export function Dialog({
  open,
  onOpenChange,
  title,
  description,
  closeLabel,
  className = '',
  children,
  initialFocusRef,
  returnFocusRef,
}: DialogProps) {
  const previousFocus = useRef<HTMLElement | null>(null);

  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="dialog-backdrop">
          <DialogPrimitive.Content
            className={`studio-dialog ${className}`.trim()}
            {...(!description ? { 'aria-describedby': undefined } : {})}
            onInteractOutside={(event) => {
              const target = event.detail.originalEvent.target;
              if (
                target instanceof Element &&
                target.closest('.studio-toast-container, .studio-toast, .studio-toast-close')
              )
                event.preventDefault();
            }}
            onOpenAutoFocus={(event) => {
              previousFocus.current =
                document.activeElement instanceof HTMLElement ? document.activeElement : null;
              if (initialFocusRef?.current) {
                event.preventDefault();
                initialFocusRef.current.focus({ preventScroll: true });
              }
            }}
            onCloseAutoFocus={(event) => {
              const target = returnFocusRef?.current ?? previousFocus.current;
              if (target?.isConnected) {
                event.preventDefault();
                target.focus({ preventScroll: true });
              }
            }}
          >
            <header>
              <div>
                <DialogPrimitive.Title asChild>
                  <h2 title={title}>{title}</h2>
                </DialogPrimitive.Title>
                {description && (
                  <DialogPrimitive.Description asChild>
                    <p>{description}</p>
                  </DialogPrimitive.Description>
                )}
              </div>
              <DialogPrimitive.Close asChild>
                <button type="button" aria-label={closeLabel}>
                  <XIcon size={18} aria-hidden="true" />
                </button>
              </DialogPrimitive.Close>
            </header>
            {children}
          </DialogPrimitive.Content>
        </DialogPrimitive.Overlay>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
