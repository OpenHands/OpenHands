import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

interface ProjectsNavState {
  /** Whether the New project dialog is open. */
  isCreating: boolean;
  /** Whether the sidebar's Projects section is folded. */
  sectionCollapsed: boolean;
  /** The last page the user saw outside a project, where Back returns. */
  pathOutsideProject: string;
}

interface ProjectsNavActions {
  openNewProject: () => void;
  closeNewProject: () => void;
  toggleSection: () => void;
  rememberPathOutsideProject: (path: string) => void;
}

/**
 * How the user moves around Projects without a projects page: the New
 * project dialog opens over whatever page is showing, the sidebar lists the
 * projects, and Back leaves a project for the page the user came from.
 */
export const useProjectsNavStore = create<
  ProjectsNavState & ProjectsNavActions
>()(
  persist(
    (set) => ({
      isCreating: false,
      sectionCollapsed: false,
      pathOutsideProject: "/",
      openNewProject: () => set({ isCreating: true }),
      closeNewProject: () => set({ isCreating: false }),
      toggleSection: () =>
        set((state) => ({ sectionCollapsed: !state.sectionCollapsed })),
      rememberPathOutsideProject: (path) => set({ pathOutsideProject: path }),
    }),
    {
      name: "openhands-projects-nav",
      storage: createJSONStorage(() => localStorage),
      partialize: (state) => ({ sectionCollapsed: state.sectionCollapsed }),
    },
  ),
);
