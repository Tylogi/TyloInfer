import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

export const executable =
  process.env.TYLOINFER_TEST_HOST ??
  fileURLToPath(
    new URL(
      '../../../../build/' +
        (process.platform === 'darwin'
          ? 'metal/tyloi-host'
          : process.platform === 'win32'
            ? 'tyloi-host.exe'
            : 'tyloi-host'),
      import.meta.url,
    ),
  );
export const native = { skip: !existsSync(executable) && !process.env.TYLOINFER_TEST_HOST, timeout: 45_000 };
