import React from "react";

/**
 * Ids with an action in flight, for lists whose items start mutations. Each
 * id stays busy until its own call settles, however many run at once: callers
 * pass a `mutateAsync` call, whose promise settles for every call, while the
 * callbacks given to `mutate` run for the latest call only.
 */
export function useBusyIds() {
  const [ids, setIds] = React.useState<ReadonlySet<string>>(new Set());

  const run = React.useCallback(
    (id: string, action: () => Promise<unknown>, onSuccess?: () => void) => {
      setIds((current) => new Set(current).add(id));
      action()
        .then(() => onSuccess?.())
        // The mutation's own onError reports the failure.
        .catch(() => undefined)
        .finally(() =>
          setIds((current) => {
            const next = new Set(current);
            next.delete(id);
            return next;
          }),
        );
    },
    [],
  );

  const isBusy = React.useCallback((id: string) => ids.has(id), [ids]);

  return { isBusy, run };
}
