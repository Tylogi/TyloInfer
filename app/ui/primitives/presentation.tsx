import { createContext, useContext, type ComponentType, type ReactNode } from 'react';
import type { DialogProps } from './Dialog';
import type { TooltipProps } from './Tooltip';
import type { JobProgress } from '@contracts/api';
import type { LoadContextDefaults } from '@contracts/rules/load-context';

// What an application must hand to the shared display code: translation, the
// job snapshot it owns, load-context defaults and the basic controls it uses.
// The shared layer never reaches into Studio or the plugin Client itself.

export type Translate = (chinese: string, english: string) => string;

export interface SharedJobState {
  jobs: JobProgress[];
}

export interface SharedPresentation {
  tr: Translate;
  useJobStore: <T>(selector: (state: SharedJobState) => T) => T;
  readLoadContext: (model?: string) => LoadContextDefaults;
  Dialog: ComponentType<DialogProps>;
  Tooltip: ComponentType<TooltipProps>;
}

const PresentationContext = createContext<SharedPresentation | null>(null);

// Both applications mount PresentationProvider at their own root (Studio through
// SettingsProvider, the plugin Client through SharedPresenters). Unit tests that
// mock those roots opt into this default instead of wrapping every render.
let testDefault: SharedPresentation | null = null;

export function setSharedPresentationTestDefault(value: SharedPresentation | null) {
  testDefault = value;
}

export interface ChildrenProps {
  children: ReactNode;
}

type PresentationProviderProps = ChildrenProps & { value: SharedPresentation };

export function PresentationProvider({ value, children }: PresentationProviderProps) {
  return <PresentationContext.Provider value={value}>{children}</PresentationContext.Provider>;
}

export function useSharedDisplay(): SharedPresentation {
  const value = useContext(PresentationContext) ?? testDefault;
  if (!value) throw new Error('Shared presentation context is missing');
  return value;
}

export function useSharedJobStore<T>(selector: (state: SharedJobState) => T): T {
  return useSharedDisplay().useJobStore(selector);
}
