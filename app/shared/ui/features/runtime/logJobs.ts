import type { Translate } from '../../primitives/presentation';
import type { LogJob } from './useLogFeed';

export function isTerminalJob(job: LogJob) {
  return ['succeeded', 'failed', 'cancelled', 'interrupted'].includes(job.status);
}

export function jobModelName(job: LogJob): string | undefined {
  const resolved = job.result?.model;
  return typeof resolved === 'string' && resolved
    ? resolved
    : typeof job.payload.model === 'string'
      ? job.payload.model
      : undefined;
}

export const statusLabel = (tr: Translate, status: string) =>
  ({
    queued: tr('排队中', 'Queued'),
    running: tr('运行中', 'Running'),
    cancelling: tr('取消中', 'Cancelling'),
    succeeded: tr('已完成', 'Completed'),
    failed: tr('失败', 'Failed'),
    interrupted: tr('已中断', 'Interrupted'),
    cancelled: tr('已取消', 'Cancelled'),
  })[status] || status;
export const jobLabel = (tr: Translate, kind: string) =>
  ({
    'model.load': tr('加载模型', 'Load model'),
    'model.unload': tr('卸载模型', 'Unload model'),
    'hub.download': tr('下载模型', 'Download model'),
    'model.download': tr('下载模型', 'Download model'),
    'download.huggingface': tr('下载模型', 'Download model'),
    'download.modelscope': tr('下载模型', 'Download model'),
    'dataset.download': tr('下载官方测评集合', 'Download official test collection'),
    'evaluate.wikitext2': 'WT2 KLD / Top1',
    'evaluate.accuracy': tr('任务测评', 'Task evaluation'),
    'benchmark.inference': tr('推理测速', 'Inference benchmark'),
    'benchmark.kernel': tr('算子测速', 'Kernel benchmark'),
    'runtime.memory.configure': tr('调整内存预算', 'Adjust memory budget'),
    'runtime.context.configure': tr('调整模型上下文', 'Change model context'),
  })[kind] || kind;
