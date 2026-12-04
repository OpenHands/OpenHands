import { createContext, useContext, type ReactNode } from "react";

/**
 * Marks a composer as the Home launcher, the only owner of the one-time Home
 * model pick. A composer without a conversation id is not necessarily Home
 * (the new-automation form has none), so the LLM-profile picker sets and shows
 * the pick only under this provider.
 */
const HomeModelPickOwnerContext = createContext(false);

export function HomeModelPickOwnerProvider({
  children,
}: {
  children: ReactNode;
}) {
  return (
    <HomeModelPickOwnerContext.Provider value>
      {children}
    </HomeModelPickOwnerContext.Provider>
  );
}

export const useOwnsHomeModelPick = () => useContext(HomeModelPickOwnerContext);
