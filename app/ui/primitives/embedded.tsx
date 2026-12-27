import { cloneElement, useEffect, useEffectEvent, useId, useRef } from 'react';
import type { DialogProps } from './Dialog';
import type { TooltipProps } from './Tooltip';

// Keep overlays inside the host's style scope without requiring React DOM portals.
export function EmbeddedDialog({
  open,
  onOpenChange,
  title,
  description,
  closeLabel,
  className = '',
  children,
  returnFocusRef,
  initialFocusRef,
}: DialogProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  const focusInitial = useEffectEvent(() => {
    initialFocusRef?.current?.focus({ preventScroll: true });
  });
  const restoreFocus = useEffectEvent((previous: Element | null) => {
    const target = returnFocusRef?.current ?? previous;
    if (target instanceof HTMLElement && target.isConnected) target.focus({ preventScroll: true });
  });
  const dismissOutside = useEffectEvent((event: MouseEvent) => {
    const dialog = ref.current;
    if (!dialog || event.target !== dialog) return;
    const { left, right, top, bottom } = dialog.getBoundingClientRect();
    if (
      event.clientX < left ||
      event.clientX > right ||
      event.clientY < top ||
      event.clientY > bottom
    )
      onOpenChange(false);
  });
  useEffect(() => {
    if (!open) return;
    const dialog = ref.current;
    if (!dialog) return;
    const previous = document.activeElement;
    const onClick = (event: MouseEvent) => dismissOutside(event);
    dialog.addEventListener('click', onClick);
    dialog.showModal();
    focusInitial();
    return () => {
      dialog.removeEventListener('click', onClick);
      dialog.close();
      restoreFocus(previous);
    };
  }, [open]);
  if (!open) return null;
  return (
    <dialog
      ref={ref}
      className={`studio-dialog ${className}`}
      aria-labelledby={id}
      aria-describedby={description ? `${id}-description` : undefined}
      onCancel={(event) => {
        event.preventDefault();
        event.stopPropagation();
        onOpenChange(false);
      }}
    >
      <header>
        <div>
          <h2 id={id}>{title}</h2>
          {description && <p id={`${id}-description`}>{description}</p>}
        </div>
        <button
          type="button"
          aria-label={closeLabel}
          onClick={() => {
            onOpenChange(false);
          }}
        >
          ×
        </button>
      </header>
      {children}
    </dialog>
  );
}
export function InlineTooltip({ content, children }: TooltipProps) {
  const id = useId();
  return (
    <span className="tylo-shared-tooltip">
      {cloneElement(children, { 'aria-describedby': id })}
      <span role="tooltip" id={id}>
        {content}
      </span>
    </span>
  );
}
