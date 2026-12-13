import React from "react";
import { useTranslation } from "react-i18next";
import { ChevronDown, ChevronRight, FolderKanban, Plus } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { NavigationLink } from "#/components/shared/navigation-link";
import { AppearancePortal } from "#/components/shared/appearance-portal";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";
import { ContextMenu } from "#/ui/context-menu";
import { ContextMenuListItem } from "#/components/features/context-menu/context-menu-list-item";
import { EllipsisButton } from "#/components/features/conversation-panel/ellipsis-button";
import { EditProjectModal } from "#/components/features/projects/edit-project-modal";
import {
  projectIdKey,
  type Project,
} from "#/api/projects-service/projects-service.api";
import {
  type ProjectNavItem,
  useProjectNavItems,
} from "#/hooks/query/use-projects";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { useNavigation } from "#/contexts/navigation-context";
import { useProjectsNavStore } from "#/stores/projects-nav-store";
import { projectPath } from "#/utils/project-paths";
import {
  hoverRevealActionClassName,
  hoverRevealYieldClassName,
} from "#/utils/hover-reveal-classes";
import { cn } from "#/utils/utils";
import { SidebarCollapsedIconSlot } from "./sidebar-collapsed-icon-slot";
import {
  SIDEBAR_ICON_BUTTON_CLASS,
  SIDEBAR_ICON_SLOT_CLASS,
  SIDEBAR_ROW_INTERACTIVE_CLASS,
  sidebarNavLabelClassName,
  sidebarNavRowClassName,
} from "./sidebar-layout";

const ICON_SIZE = 18;
/** Projects shown before "Show all". */
const SHOWN_PROJECTS = 5;
/** A cap on the menu's height, to open it upward near the bottom. */
const MENU_HEIGHT = 140;

/** A project opens on its coordinator, the conversation the user talks to. */
const projectOpenPath = (project: Project) =>
  project.coordinator_conversation_id
    ? `/conversations/${projectIdKey(project.coordinator_conversation_id)}`
    : projectPath(project.id);

type ProjectMenuPosition = { top: number; left?: number; right?: number };

/** Fixed coordinates for a menu at a point, flipped up near the bottom. */
const menuPositionAt = (
  point: { top: number; left?: number; right?: number },
  anchorTop: number,
): ProjectMenuPosition => {
  const flip = point.top + MENU_HEIGHT > window.innerHeight;
  return {
    top: flip ? Math.max(8, anchorTop - MENU_HEIGHT) : point.top,
    ...(point.left !== undefined ? { left: point.left } : {}),
    ...(point.right !== undefined ? { right: point.right } : {}),
  };
};

function ProjectMenu({
  position,
  onBoard,
  onRename,
  onDelete,
  onClose,
}: {
  position: ProjectMenuPosition;
  onBoard: () => void;
  onRename: () => void;
  onDelete: () => void;
  onClose: () => void;
}) {
  const { t } = useTranslation("openhands");
  const ref = useClickOutsideElement<HTMLUListElement>(onClose);
  useCloseOnEscape(true, onClose);
  const run = (action: () => void) => () => {
    onClose();
    action();
  };
  return (
    <AppearancePortal>
      <ContextMenu
        ref={ref}
        testId="sidebar-project-menu"
        theme="popover"
        position="none"
        alignment="none"
        spacing="none"
        style={
          {
            "--project-menu-top": `${position.top}px`,
            "--project-menu-left":
              position.left === undefined ? undefined : `${position.left}px`,
            "--project-menu-right":
              position.right === undefined ? undefined : `${position.right}px`,
          } as React.CSSProperties
        }
        className="fixed top-(--project-menu-top) left-(--project-menu-left) right-(--project-menu-right) z-100000 min-w-40 w-max"
      >
        <ContextMenuListItem
          testId="sidebar-project-board"
          onClick={run(onBoard)}
        >
          {t(I18nKey.PROJECTS$BOARD)}
        </ContextMenuListItem>
        <ContextMenuListItem
          testId="sidebar-project-rename"
          onClick={run(onRename)}
        >
          {t(I18nKey.BUTTON$RENAME)}
        </ContextMenuListItem>
        <ContextMenuListItem
          testId="sidebar-project-delete"
          onClick={run(onDelete)}
        >
          {t(I18nKey.PROJECTS$DELETE)}
        </ContextMenuListItem>
      </ContextMenu>
    </AppearancePortal>
  );
}

function ProjectRow({
  item,
  menuOpen,
  onOpenMenu,
  onNavigate,
}: {
  item: ProjectNavItem;
  menuOpen: boolean;
  onOpenMenu: (position: ProjectMenuPosition) => void;
  onNavigate?: () => void;
}) {
  const { t } = useTranslation("openhands");
  const { project, needsYou, working } = item;
  const anchorRef = React.useRef<HTMLButtonElement>(null);
  let state: React.ReactNode = null;
  if (needsYou > 0) {
    state = (
      <span
        data-testid="sidebar-project-needs-you"
        aria-label={t(I18nKey.PROJECTS$NEEDS_YOU_COUNT, { count: needsYou })}
        className="rounded-full bg-primary px-1.5 text-2xs font-semibold leading-4.5 text-on-accent"
      >
        {needsYou}
      </span>
    );
  } else if (working) {
    state = (
      <span
        data-testid="sidebar-project-working"
        className="text-xs text-muted"
      >
        {t(I18nKey.PROJECTS$GROUP_WORKING)}
      </span>
    );
  }
  return (
    <li
      className="group relative"
      data-testid="sidebar-project"
      onContextMenu={(event) => {
        event.preventDefault();
        onOpenMenu(
          menuPositionAt(
            { top: event.clientY, left: event.clientX },
            event.clientY,
          ),
        );
      }}
    >
      <NavigationLink
        to={projectOpenPath(project)}
        onClick={onNavigate}
        data-testid="sidebar-project-link"
        className={cn(
          sidebarNavRowClassName(),
          SIDEBAR_ROW_INTERACTIVE_CLASS.idle,
          "pr-2.5",
        )}
      >
        <span className={SIDEBAR_ICON_SLOT_CLASS}>
          <FolderKanban width={16} height={16} aria-hidden />
        </span>
        <span className="min-w-0 flex-1 truncate">{project.name}</span>
        {state ? (
          <span className={cn("shrink-0", hoverRevealYieldClassName(menuOpen))}>
            {state}
          </span>
        ) : null}
      </NavigationLink>
      <span
        className={cn(
          "absolute right-1.5 top-1/2 -translate-y-1/2",
          hoverRevealActionClassName(menuOpen),
        )}
      >
        <EllipsisButton
          ref={anchorRef}
          testId="sidebar-project-more"
          ariaLabel={t(I18nKey.COMMON$MORE_OPTIONS)}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            const rect = anchorRef.current?.getBoundingClientRect();
            if (!rect) return;
            onOpenMenu(
              menuPositionAt(
                {
                  top: rect.bottom + 4,
                  right: Math.max(8, window.innerWidth - rect.right),
                },
                rect.top,
              ),
            );
          }}
        />
      </span>
    </li>
  );
}

/**
 * The projects as rows: a click opens the project's coordinator; the row's
 * menu (its ⋮ or a right click) opens the board, renames or deletes it.
 */
function ProjectList({
  items,
  onNavigate,
}: {
  items: ProjectNavItem[];
  onNavigate?: () => void;
}) {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const [showAll, setShowAll] = React.useState(false);
  const [menu, setMenu] = React.useState<{
    project: Project;
    position: ProjectMenuPosition;
  } | null>(null);
  const [editing, setEditing] = React.useState<{
    project: Project;
    deleting: boolean;
  } | null>(null);
  const shown = showAll ? items : items.slice(0, SHOWN_PROJECTS);
  return (
    <>
      <ul className="flex flex-col gap-0.5" data-testid="sidebar-projects-list">
        {shown.map((item) => (
          <ProjectRow
            key={item.project.id}
            item={item}
            menuOpen={menu?.project.id === item.project.id}
            onOpenMenu={(position) =>
              setMenu({ project: item.project, position })
            }
            onNavigate={onNavigate}
          />
        ))}
      </ul>
      {items.length > SHOWN_PROJECTS ? (
        <button
          type="button"
          data-testid="sidebar-projects-show-all"
          onClick={() => setShowAll((value) => !value)}
          className="w-fit cursor-pointer rounded-md py-1 pl-9.5 pr-2 text-left text-xs font-medium text-muted hover:text-contrast"
        >
          {showAll
            ? t(I18nKey.PROJECTS$SHOW_FEWER)
            : t(I18nKey.PROJECTS$SHOW_ALL, { count: items.length })}
        </button>
      ) : null}
      {menu ? (
        <ProjectMenu
          position={menu.position}
          onClose={() => setMenu(null)}
          onBoard={() => {
            onNavigate?.();
            navigate(projectPath(menu.project.id));
          }}
          onRename={() =>
            setEditing({ project: menu.project, deleting: false })
          }
          onDelete={() => setEditing({ project: menu.project, deleting: true })}
        />
      ) : null}
      {editing ? (
        <EditProjectModal
          project={editing.project}
          confirmingDelete={editing.deleting}
          onClose={() => setEditing(null)}
          onDeleted={() => setEditing(null)}
        />
      ) : null}
    </>
  );
}

/**
 * The Projects entry of the app navigation. With no projects it is a row
 * that opens New project; once there are projects, the expanded sidebar
 * lists them in {@link SidebarProjectsSection} instead, and the collapsed
 * rail keeps an icon that shows them in a popover.
 */
export function SidebarProjectsNavItem({ collapsed }: { collapsed: boolean }) {
  const { t } = useTranslation("openhands");
  const { items, isLoaded } = useProjectNavItems();
  const openNewProject = useProjectsNavStore((state) => state.openNewProject);
  const [popoverOpen, setPopoverOpen] = React.useState(false);
  const anchorRef = React.useRef<HTMLButtonElement>(null);
  const label = t(I18nKey.PROJECTS$TITLE);

  if (!isLoaded) return null;
  if (items.length > 0 && !collapsed) return null;

  const icon = <FolderKanban width={ICON_SIZE} height={ICON_SIZE} />;
  const hasProjects = items.length > 0;
  const button = (
    <button
      ref={anchorRef}
      type="button"
      data-testid="sidebar-projects-button"
      aria-label={collapsed ? label : undefined}
      aria-haspopup={hasProjects ? "dialog" : undefined}
      aria-expanded={hasProjects ? popoverOpen : undefined}
      onClick={() =>
        hasProjects ? setPopoverOpen((open) => !open) : openNewProject()
      }
      className={cn(
        sidebarNavRowClassName({ collapsed }),
        "cursor-pointer",
        !collapsed && SIDEBAR_ROW_INTERACTIVE_CLASS.idle,
      )}
    >
      {collapsed ? (
        <SidebarCollapsedIconSlot active={popoverOpen}>
          {icon}
        </SidebarCollapsedIconSlot>
      ) : (
        <span className={SIDEBAR_ICON_SLOT_CLASS}>{icon}</span>
      )}
      <span className={sidebarNavLabelClassName(collapsed)}>{label}</span>
    </button>
  );
  return (
    <>
      {collapsed ? (
        <StyledTooltip content={label} placement="right">
          {button}
        </StyledTooltip>
      ) : (
        button
      )}
      {popoverOpen && hasProjects ? (
        <ProjectsPopover
          items={items}
          anchor={anchorRef}
          onClose={() => setPopoverOpen(false)}
        />
      ) : null}
    </>
  );
}

function ProjectsPopover({
  items,
  anchor,
  onClose,
}: {
  items: ProjectNavItem[];
  anchor: React.RefObject<HTMLButtonElement | null>;
  onClose: () => void;
}) {
  const rect = anchor.current?.getBoundingClientRect();
  const ref = useClickOutsideElement<HTMLDivElement>(onClose, anchor);
  useCloseOnEscape(true, onClose, anchor);
  if (!rect) return null;
  const position = menuPositionAt(
    { top: rect.top, left: rect.right + 8 },
    rect.top,
  );
  return (
    <AppearancePortal>
      <div
        ref={ref}
        role="dialog"
        data-testid="sidebar-projects-popover"
        style={
          {
            "--project-menu-top": `${position.top}px`,
            "--project-menu-left": `${position.left}px`,
          } as React.CSSProperties
        }
        className="fixed top-(--project-menu-top) left-(--project-menu-left) z-100000 flex w-64 flex-col rounded-md border border-border-subtle bg-tertiary p-1.5 text-foreground shadow-lg"
      >
        <ProjectsHeader onCreate={onClose} />
        <ProjectList items={items} onNavigate={onClose} />
      </div>
    </AppearancePortal>
  );
}

function ProjectsHeader({
  collapsible = false,
  onCreate,
}: {
  collapsible?: boolean;
  onCreate?: () => void;
}) {
  const { t } = useTranslation("openhands");
  const collapsedSection = useProjectsNavStore(
    (state) => state.sectionCollapsed,
  );
  const toggleSection = useProjectsNavStore((state) => state.toggleSection);
  const openNewProject = useProjectsNavStore((state) => state.openNewProject);
  const label = t(I18nKey.PROJECTS$TITLE);
  const Chevron = collapsedSection ? ChevronRight : ChevronDown;
  return (
    <div className="flex min-w-0 items-center gap-1 py-1 pl-2.5 pr-1">
      {collapsible ? (
        <button
          type="button"
          data-testid="sidebar-projects-toggle"
          aria-expanded={!collapsedSection}
          onClick={toggleSection}
          className="flex min-w-0 cursor-pointer items-center gap-1 text-sm font-medium text-muted hover:text-contrast"
        >
          <Chevron width={14} height={14} aria-hidden />
          <span className="truncate">{label}</span>
        </button>
      ) : (
        <span className="truncate text-sm font-medium text-muted">{label}</span>
      )}
      <button
        type="button"
        data-testid="sidebar-new-project"
        aria-label={t(I18nKey.PROJECTS$NEW)}
        title={t(I18nKey.PROJECTS$NEW)}
        onClick={() => {
          onCreate?.();
          openNewProject();
        }}
        className={cn(
          SIDEBAR_ICON_BUTTON_CLASS,
          "ml-auto text-muted hover:bg-surface-raised hover:text-contrast",
        )}
      >
        <Plus width={14} height={14} />
      </button>
    </div>
  );
}

/**
 * The expanded sidebar's list of projects, between the app navigation and
 * the conversations. Shown only once the user has a project.
 */
export function SidebarProjectsSection() {
  const { items, isLoaded } = useProjectNavItems();
  const collapsedSection = useProjectsNavStore(
    (state) => state.sectionCollapsed,
  );
  if (!isLoaded || items.length === 0) return null;
  return (
    <section
      data-testid="sidebar-projects"
      className="mt-2 flex project-sidebar-height shrink-0 flex-col overflow-y-auto pr-2.5 custom-scrollbar"
    >
      <ProjectsHeader collapsible />
      {collapsedSection ? null : <ProjectList items={items} />}
    </section>
  );
}
