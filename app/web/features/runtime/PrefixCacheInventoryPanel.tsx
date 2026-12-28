import type { PrefixCacheInventory } from '@contracts/api/runtime-settings';
import { PrefixCacheInventoryPanel as Inventory } from '@ui/features/runtime/PrefixCacheInventoryPanel';
import { runtimeApi } from '../../api/runtime';
import { useRuntime } from '../../app/RuntimeProvider';
import { hasSeparateVram } from '@ui/features/runtime/memoryArchitecture';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useSettings } from '../settings/SettingsProvider';
import { errorMessage, formatBytes, formatNumber } from '@contracts/format/numbers';
import { studioConfirm } from '../../platform/studio';
import { toast } from '../../stores/toastStore';

export function PrefixCacheInventoryPanel() {
  const { tr } = useSettings();
  const { connectionRevision, refreshRuntime, runtime } = useRuntime();
  const connectionScope = useConnectionScope();
  async function clear(inventory: PrefixCacheInventory, namespace?: string) {
    const current = connectionScope();
    const group = inventory.data.find((item) => item.id === namespace);
    const message = namespace
      ? tr(
          `清理此缓存组（${formatBytes(group?.bytes ?? 0)}）？模型文件和聊天记录不会删除。`,
          `Clear this cache group (${formatBytes(group?.bytes ?? 0)})? Model files and chat history will be kept.`,
        )
      : hasSeparateVram(runtime) && runtime?.prefix_cache_hot_tier !== 'ram'
        ? tr(
            `清理全部前缀缓存（${formatBytes(inventory.total_bytes)}），包括未载入模型的 SSD 缓存、RAM 前缀缓存与显存热缓存？模型文件和聊天记录不会删除。`,
            `Clear all prefix caches (${formatBytes(inventory.total_bytes)}), including unloaded models’ SSD caches, RAM prefixes and VRAM hot caches? Model files and chat history will be kept.`,
          )
        : tr(
            `清理全部前缀缓存（${formatBytes(inventory.total_bytes)}），包括未载入模型的 SSD 缓存与 RAM 热缓存？模型文件和聊天记录不会删除。`,
            `Clear all prefix caches (${formatBytes(inventory.total_bytes)}), including unloaded models’ SSD caches and RAM hot caches? Model files and chat history will be kept.`,
          );

    try {
      if (!(await studioConfirm(message)) || !current()) return false;
      const result = await runtimeApi.purgePrefixCache(namespace);
      if (!current()) return false;
      try {
        await refreshRuntime(false);
      } catch (cause) {
        if (current()) toast.error(errorMessage(cause, tr));
      }
      if (!current()) return false;
      const summary = tr(
        `已清理 ${formatNumber(result.removed_blocks)} 个块，释放 ${formatBytes(result.released_bytes)}`,
        `Cleared ${formatNumber(result.removed_blocks)} blocks; released ${formatBytes(result.released_bytes)}`,
      );
      if (result.failed_blocks)
        toast.error(`${summary} · ${tr('部分块未能删除', 'Some blocks could not be removed')}`);
      else toast.success(summary);
      return true;
    } catch (cause) {
      if (current()) toast.error(errorMessage(cause, tr));
      return false;
    }
  }
  return (
    <Inventory
      key={connectionRevision}
      tr={tr}
      api={runtimeApi}
      onClear={clear}
      onError={(message) => toast.error(message)}
      autoRefresh
    />
  );
}
