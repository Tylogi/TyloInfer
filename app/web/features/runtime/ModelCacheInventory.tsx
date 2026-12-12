import { useEffect, useState } from 'react';
import {
  modelObjects,
  type CacheInventory,
  type CacheQuery,
  type ModelDescription,
} from '../../shared/api/resources/modelObjects';
import { useSettings } from '../settings/SettingsProvider';
import { errorMessage, formatBytes } from '@shared/formatters';
import { studioConfirm } from '../../studio';

export function ModelCacheInventory({ model }: { model: ModelDescription }) {
  const { tr } = useSettings();
  const [query, setQuery] = useState<CacheQuery>({ offset: 0, limit: 50 }),
    [inventory, setInventory] = useState<CacheInventory | null>(null),
    [search, setSearch] = useState(''),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [revision, setRevision] = useState(0);
  const [text, setText] = useState<{
    namespace: string;
    id: string;
    text: string;
    offset: number;
    characters: number;
  } | null>(null);
  useEffect(() => {
    let current = true;
    setError('');
    void modelObjects
      .cacheEntries(model.id, query)
      .then((value) => {
        if (current) setInventory(value);
      })
      .catch((cause) => {
        if (current) setError(errorMessage(cause));
      });
    return () => {
      current = false;
    };
  }, [model.id, query, revision]);
  async function read(namespace: string, id: string, offset = 0) {
    setBusy(true);
    setError('');
    try {
      setText({
        namespace,
        id,
        ...(await modelObjects.cacheText(model.id, namespace, id, offset)),
      });
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  async function purge() {
    if (
      !(await studioConfirm(
        tr('删除该模型的磁盘前缀缓存？', 'Delete this model’s disk prefix cache?'),
      ))
    )
      return;
    setBusy(true);
    setError('');
    try {
      const result = await modelObjects.purgeCache(model.id, query.namespace);
      if (result.failed)
        throw new Error(
          tr(
            '部分缓存已改变，未删除。请刷新后重试。',
            'Some cache files changed and were kept. Refresh and retry.',
          ),
        );
      setText(null);
      setRevision((value) => value + 1);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  return (
    <section>
      <h2>{tr('磁盘前缀缓存', 'Disk prefix cache')}</h2>
      {error && <p role="alert">{error}</p>}
      <form
        className="setting-row"
        onSubmit={(event) => {
          event.preventDefault();
          setQuery({ ...query, query: search, offset: 0 });
        }}
      >
        <label>
          {tr('搜索缓存', 'Search cache')}
          <input value={search} onChange={(event) => setSearch(event.target.value)} />
        </label>
        <label>
          {tr('搜索范围', 'Search in')}
          <select
            value={query.searchIn ?? 'all'}
            onChange={(event) =>
              setQuery({
                ...query,
                searchIn: event.target.value as CacheQuery['searchIn'],
                offset: 0,
              })
            }
          >
            <option value="all">{tr('编号和文本', 'ID and text')}</option>
            <option value="id">ID</option>
            <option value="text">{tr('文本', 'Text')}</option>
          </select>
        </label>
        <button>{tr('搜索', 'Search')}</button>
      </form>
      <div className="setting-row">
        <label>
          {tr('文本状态', 'Text status')}
          <select
            value={query.text ?? 'all'}
            onChange={(event) =>
              setQuery({ ...query, text: event.target.value as CacheQuery['text'], offset: 0 })
            }
          >
            <option value="all">{tr('全部', 'All')}</option>
            <option value="saved">{tr('已保存', 'Saved')}</option>
            <option value="missing">{tr('未保存', 'Missing')}</option>
          </select>
        </label>
        <label>
          {tr('前缀状态', 'Prefix status')}
          <select
            value={query.chain ?? 'all'}
            onChange={(event) =>
              setQuery({ ...query, chain: event.target.value as CacheQuery['chain'], offset: 0 })
            }
          >
            <option value="all">{tr('全部', 'All')}</option>
            <option value="complete">{tr('完整', 'Complete')}</option>
            <option value="incomplete">{tr('不完整', 'Incomplete')}</option>
          </select>
        </label>
        <label>
          {tr('排序', 'Sort')}
          <select
            value={query.sort ?? 'recent'}
            onChange={(event) =>
              setQuery({ ...query, sort: event.target.value as CacheQuery['sort'], offset: 0 })
            }
          >
            <option value="recent">{tr('最近使用', 'Recent')}</option>
            <option value="oldest">{tr('最早使用', 'Oldest')}</option>
            <option value="size">{tr('容量', 'Size')}</option>
            <option value="length">{tr('长度', 'Length')}</option>
          </select>
        </label>
        <button disabled={busy} onClick={() => setRevision((value) => value + 1)}>
          {tr('刷新缓存', 'Refresh cache')}
        </button>
      </div>
      {inventory && (
        <>
          <p>
            {inventory.count} {tr('个缓存块', 'blocks')} · {formatBytes(inventory.bytes)}
          </p>
          {inventory.textSearchUnavailable && (
            <p role="status">
              {tr(
                '部分文本无法解码，搜索结果不完整。',
                'Some text could not be decoded; search results are incomplete.',
              )}
            </p>
          )}
          <label>
            {tr('缓存命名空间', 'Cache namespace')}
            <select
              value={query.namespace ?? ''}
              onChange={(event) =>
                setQuery({ ...query, namespace: event.target.value || undefined, offset: 0 })
              }
            >
              <option value="">{tr('全部', 'All')}</option>
              {inventory.namespaces.map((namespace) => (
                <option key={namespace}>{namespace}</option>
              ))}
            </select>
          </label>
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>{tr('前缀长度', 'Prefix tokens')}</th>
                <th>{tr('容量', 'Size')}</th>
                <th>{tr('状态', 'State')}</th>
                <th>{tr('文本', 'Text')}</th>
              </tr>
            </thead>
            <tbody>
              {inventory.entries.map((entry) => (
                <tr key={`${entry.namespace}:${entry.id}`}>
                  <td title={entry.id}>{entry.id.slice(0, 16)}</td>
                  <td>{entry.prefixTokens}</td>
                  <td>{formatBytes(entry.bytes)}</td>
                  <td>
                    {entry.completeChain ? tr('完整', 'Complete') : tr('不完整', 'Incomplete')}
                  </td>
                  <td>
                    <button
                      disabled={busy || !entry.textAvailable || !entry.completeChain}
                      onClick={() => void read(entry.namespace, entry.id)}
                    >
                      {tr('查看文本', 'View text')}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="setting-row">
            <button
              disabled={!inventory.offset}
              onClick={() =>
                setQuery({ ...query, offset: Math.max(0, inventory.offset - inventory.limit) })
              }
            >
              {tr('上一页', 'Previous page')}
            </button>
            <span>
              {inventory.offset + inventory.entries.length} / {inventory.matched}
            </span>
            <button
              disabled={inventory.offset + inventory.limit >= inventory.matched}
              onClick={() => setQuery({ ...query, offset: inventory.offset + inventory.limit })}
            >
              {tr('下一页', 'Next page')}
            </button>
            <button
              disabled={
                busy ||
                model.state === 'loaded' ||
                model.state === 'loading' ||
                model.state === 'unloading' ||
                model.activeRequests > 0
              }
              onClick={() => void purge()}
            >
              {tr('删除磁盘缓存', 'Delete disk cache')}
            </button>
          </div>
        </>
      )}
      {text && (
        <section>
          <pre>{text.text}</pre>
          <div className="setting-row">
            <button
              disabled={busy || !text.offset}
              onClick={() => void read(text.namespace, text.id, Math.max(0, text.offset - 16384))}
            >
              {tr('上一段', 'Previous text')}
            </button>
            <span>
              {text.offset + text.text.length} / {text.characters}
            </span>
            <button
              disabled={busy || text.offset + text.text.length >= text.characters}
              onClick={() => void read(text.namespace, text.id, text.offset + 16384)}
            >
              {tr('下一段', 'Next text')}
            </button>
          </div>
        </section>
      )}
    </section>
  );
}
