import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';

test('analysis reads real per-row TQ expert precision without decoding weights or importing a server', async () => {
  const python =
    process.env.TYLOINFER_ADAPTER_PYTHON ??
    fileURLToPath(
      new URL(
        process.platform === 'win32' ? '../../../tyloinfer/.venv/Scripts/python.exe' : '../../../tyloinfer/.venv/bin/python',
        import.meta.url,
      ),
    );
  const script = String.raw`
import json, tempfile, sys
from pathlib import Path
import numpy as np
from tyloinfer.tools.model_analysis import analysis
from tyloinfer.formats.header import FileHeader
from tyloinfer.formats.io import save, MMapTensorStore
from tyloinfer.formats.tq import TQTensor, TQExpertTensor
q=np.asarray([2,2,8,8],dtype=np.uint64)
words=q*8
descriptors=np.r_[np.uint64(0),np.cumsum(words[:-1])]
descriptors|=(q-1)<<np.uint64(32)
descriptors|=np.uint64(0x3c00)<<np.uint64(40)
tensor=TQTensor(len(q),256,16,False,descriptors,np.full(len(q)*8,0x89,dtype=np.uint8),np.zeros(int(words.sum())*4,dtype=np.uint8))
with tempfile.TemporaryDirectory() as directory:
    path=Path(directory)/'fixture.tq'
    save(path,FileHeader(model_arch='test'),{'model.block.0.mlp.experts.gate_up.weight':TQExpertTensor((tensor,),16)})
    def no_decode(*args): raise AssertionError('Analysis decoded weights')
    MMapTensorStore.__getitem__=no_decode
    result=analysis({'path':str(path),'format':'tq'},{'config':{},'tensors':{}})
    assert not any(name=='tyloinfer.server' or name.startswith('tyloinfer.server.') for name in sys.modules)
    print(json.dumps(result))
`;
  const { stdout } = await promisify(execFile)(python, ['-c', script], {
    cwd: fileURLToPath(new URL('../../../', import.meta.url)),
  });
  const result = JSON.parse(stdout);
  assert.equal(result.experts.length, 2);
  assert.equal(result.experts[0].layer, 0);
  assert.equal(result.experts[0].projection, 'gate');
  assert.equal(result.experts[1].projection, 'up');
  assert.ok(result.experts[1].bitsPerWeight > result.experts[0].bitsPerWeight + 5);
  assert.deepEqual(result.tensors['model.block.0.mlp.experts.gate_up.weight'].shape, [1, 4, 16]);
});
