// Toast data shapes shared by the Studio web app and the plugin Client.

export type ToastType = 'error' | 'success' | 'info' | 'warning';

export interface ToastOptions {
  title?: string;
  duration?: number;
  id?: string;
}

export interface ToastItemData extends ToastOptions {
  id: string;
  revision: number;
  type: ToastType;
  message: string;
}
