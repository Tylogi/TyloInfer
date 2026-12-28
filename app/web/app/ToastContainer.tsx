import { ToastList } from '@ui/primitives/Toast';
import { useToastStore } from '../stores/toastStore';

export function ToastContainer() {
  const toasts = useToastStore((state) => state.toasts);
  const dismissToast = useToastStore((state) => state.dismissToast);

  return <ToastList toasts={toasts} onDismiss={dismissToast} />;
}
