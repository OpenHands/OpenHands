import React from "react";

const HomeComposerContext = React.createContext(false);

/**
 * Whether this composer starts a Home chat. A Home LLM pick applies to that
 * one chat and leaves the saved Agent Profile and the org-wide active LLM
 * profile untouched, so only a composer that can launch that chat opts in.
 * Every other pre-conversation composer (the automation setup form) stays out.
 */
export function useIsHomeComposer(): boolean {
  return React.useContext(HomeComposerContext);
}

export function HomeComposerProvider({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <HomeComposerContext.Provider value>
      {children}
    </HomeComposerContext.Provider>
  );
}
