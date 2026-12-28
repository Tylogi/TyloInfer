import { useRef, useState } from 'react';
import { Dialog } from '../primitives/Dialog';

interface DialogFixtureProps {
  explicitTarget?: boolean;
}

export function DialogFixture({ explicitTarget = false }: DialogFixtureProps) {
  const [open, setOpen] = useState(false);
  const returnFocusRef = useRef<HTMLButtonElement | null>(null);
  return (
    <>
      <button
        type="button"
        ref={returnFocusRef}
        onClick={() => {
          setOpen(true);
        }}
      >
        入口一
      </button>
      <button
        type="button"
        onClick={() => {
          setOpen(true);
        }}
      >
        入口二
      </button>
      <Dialog
        open={open}
        onOpenChange={setOpen}
        title="模型目录"
        description="选择服务器上的目录"
        closeLabel="关闭目录"
        returnFocusRef={explicitTarget ? returnFocusRef : undefined}
      >
        <input aria-label="目录路径" />
        <button
          type="button"
          onClick={() => {
            setOpen(false);
          }}
        >
          确认目录
        </button>
      </Dialog>
    </>
  );
}
