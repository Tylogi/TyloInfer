import { setSharedPresentationTestDefault, type Translate } from '@ui/primitives/presentation';
import { readLoadContext } from '../features/models/loadContextDefaults';
import { Dialog } from '@ui/primitives/Dialog';
import { Tooltip } from '@ui/primitives/Tooltip';
import { useJobStore } from '../stores/jobStore';

// The app roots mount the shared presentation; unit tests that mock
// SettingsProvider install the same wiring here, with their own language.
export function installStudioSharedPresentation(tr: Translate) {
  setSharedPresentationTestDefault({
    tr,
    useJobStore: (selector) => useJobStore(selector),
    readLoadContext,
    Dialog,
    Tooltip,
  });
}
