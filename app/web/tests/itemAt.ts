export function itemAt<T>(items: ArrayLike<T>, index: number): T {
  const item = items[index];
  if (item === undefined)
    throw new Error(`Expected item at index ${index} (length ${items.length})`);
  return item;
}
