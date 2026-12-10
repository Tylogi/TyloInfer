import { setSharedPresentationTestDefault, type Translate } from '@shared/presentation';
import { Dialog } from '../shared/ui/Dialog';
import { Switch } from '../shared/ui/Switch';
import { Tooltip } from '../shared/ui/Tooltip';

// The app roots mount the shared presentation; unit tests that mock
// SettingsProvider install the same wiring here, with their own language.
export function useStudioSharedPresentation(tr: Translate) {
  setSharedPresentationTestDefault({
    tr,
    primitives: { Dialog, Switch, Tooltip },
  });
}
