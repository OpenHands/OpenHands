import { useCallback } from "react";
import { useFilter } from "react-aria-components";
import { getProviderId } from "#/utils/map-provider";

export function useProviderFilter() {
  const { contains } = useFilter({ sensitivity: "base" });
  return useCallback(
    (label: string, query: string) =>
      contains(label, query) || contains(getProviderId(label), query),
    [contains],
  );
}
