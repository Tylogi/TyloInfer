import { assert } from 'vitest';
export function itemAt<T>(items: ArrayLike<T>, index: number): T {
  const item = items[index];
  assert(item !== undefined, `Missing item at index ${index} (length ${items.length})`);
  return item;
}
