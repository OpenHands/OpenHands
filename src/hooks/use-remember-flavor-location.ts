import React from "react";
import { rememberFlavorLocation } from "#/flavors/last-location";
import { getActiveFlavor } from "#/flavors/registry";

/**
 * Under a flavor's mount, keep track of the conversation the user has open so
 * the flavor switcher can bring them back to it. Does nothing at the build's
 * own path.
 */
export function useRememberFlavorLocation(pathname: string): void {
  React.useEffect(() => {
    const flavor = getActiveFlavor();
    if (flavor) rememberFlavorLocation(flavor.id, pathname);
  }, [pathname]);
}
