import '../styles/primitives.css';
import { useCallback, useEffect, useEffectEvent, useRef, useState } from 'react';
import { CheckCircleIcon } from '@phosphor-icons/react/CheckCircle';
import { InfoIcon } from '@phosphor-icons/react/Info';
import { WarningCircleIcon } from '@phosphor-icons/react/WarningCircle';
import { WarningIcon } from '@phosphor-icons/react/Warning';
import { XIcon } from '@phosphor-icons/react/X';
import type { ToastItemData } from '@contracts/api/toast';

export interface ToastItemProps {
  toast: ToastItemData;

  onDismiss: (id: string, revision?: number) => void;

  dismissLabel?: string;
}

export function ToastItem({ toast, onDismiss, dismissLabel = '关闭通知' }: ToastItemProps) {
  const { id, revision, type, message, title, duration } = toast;
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const remainingTimeRef = useRef(duration ?? 0);
  const [hovered, setHovered] = useState(false);
  const dismiss = useEffectEvent(onDismiss);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  useEffect(() => {
    remainingTimeRef.current = duration ?? 0;
  }, [duration, id, revision]);

  useEffect(
    function startTimer() {
      clearTimer();
      if (hovered || !duration || duration <= 0) return;
      const startedAt = Date.now();
      timerRef.current = setTimeout(() => {
        dismiss(id, revision);
      }, remainingTimeRef.current);

      return () => {
        clearTimer();
        const elapsed = Date.now() - startedAt;
        remainingTimeRef.current = Math.max(remainingTimeRef.current - elapsed, 1000);
      };
    },
    [clearTimer, duration, hovered, id, revision],
  );

  return (
    <div
      className={`studio-toast studio-toast-${type}`}
      role={type === 'error' ? 'alert' : 'status'}
      aria-live={type === 'error' ? 'assertive' : 'polite'}
      aria-atomic="true"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <div className="studio-toast-icon" aria-hidden="true">
        {type === 'error' && <WarningCircleIcon size={18} weight="fill" />}
        {type === 'success' && <CheckCircleIcon size={18} weight="fill" />}
        {type === 'warning' && <WarningIcon size={18} weight="fill" />}
        {type === 'info' && <InfoIcon size={18} weight="fill" />}
      </div>
      <div className="studio-toast-content">
        {title && <div className="studio-toast-title">{title}</div>}
        <div className="studio-toast-message">{message}</div>
      </div>
      <button
        type="button"
        className="studio-toast-close"
        onClick={() => {
          onDismiss(id, revision);
        }}
        aria-label={dismissLabel}
      >
        <XIcon size={14} aria-hidden="true" />
      </button>
    </div>
  );
}

interface ToastListProps extends Omit<ToastItemProps, 'toast'> {
  toasts: readonly ToastItemData[];
  label?: string;
}

export function ToastList({ toasts, onDismiss, label = '通知提示', dismissLabel }: ToastListProps) {
  if (toasts.length === 0) return null;

  return (
    <div className="studio-toast-container" role="region" aria-label={label} tabIndex={-1}>
      {toasts.map((item) => (
        <ToastItem key={item.id} toast={item} onDismiss={onDismiss} dismissLabel={dismissLabel} />
      ))}
    </div>
  );
}
