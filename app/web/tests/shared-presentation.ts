import { setSharedPresentationTestDefault, type Translate } from '@shared/presentation';
import { readLoadContext } from '../features/models/loadContextDefaults';
import { Dialog } from '../shared/ui/Dialog';
import { Switch } from '../shared/ui/Switch';
import { Tooltip } from '../shared/ui/Tooltip';
import { useJobStore } from '../stores/jobStore';

// The app roots mount the shared presentation; unit tests that mock
// SettingsProvider install the same wiring here, with their own language.
export function installStudioSharedPresentation(tr: Translate) {
  setSharedPresentationTestDefault({
    tr,
    useJobStore: (selector) => useJobStore(selector),
    readLoadContext,
    primitives: { Dialog, Switch, Tooltip },
  });
}
