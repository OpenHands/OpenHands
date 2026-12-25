import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import MembersSettingsScreen from "#/routes/members-settings";
import {
  membersService,
  MembersServiceError,
} from "#/api/members-service/members-service.api";
import { MEMBERS_QUERY_KEYS } from "#/hooks/query/query-keys";
import type {
  CurrentMember,
  Member,
} from "#/api/members-service/members-service.types";

const writer: CurrentMember = {
  id: "m-ada",
  display_name: "Ada",
  avatar_url: null,
  role: "write",
  is_guest: false,
};

/** Render with a client the test can drive, to stand in for a poll. */
function renderWithClient() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <QueryClientProvider client={client}>
      <MembersSettingsScreen />
    </QueryClientProvider>,
  );
  return client;
}

const signedIn = (member: CurrentMember) => ({
  signInAvailable: true,
  member,
});

const member = (overrides: Partial<Member>): Member => ({
  id: "m-x",
  display_name: "X",
  avatar_url: null,
  role: "read",
  status: "active",
  is_guest: false,
  identities: [],
  signed_in: false,
  last_seen: null,
  ...overrides,
});

const ada = member({
  id: "m-ada",
  display_name: "Ada",
  role: "write",
  signed_in: true,
  identities: [
    {
      provider: "github",
      display_login: "ada",
      profile_url: "https://github.com/ada",
    },
  ],
});
const grace = member({ id: "m-grace", display_name: "Grace", role: "write" });
const guest = member({
  id: "m-guest",
  display_name: "Guest",
  is_guest: true,
  signed_in: true,
});

const rowFor = (name: string) =>
  screen
    .getAllByTestId("member-item")
    .find((row) => within(row).queryByText(name))!;

describe("Members settings", () => {
  beforeEach(() => {
    vi.spyOn(membersService, "listInvites").mockResolvedValue([]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("lists every member with whether they are signed in", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([
      ada,
      grace,
      guest,
    ]);

    renderWithProviders(<MembersSettingsScreen />);

    await screen.findByTestId("members-table");
    expect(
      within(rowFor("Ada")).getByTestId("member-status"),
    ).toHaveTextContent("MEMBERS$SIGNED_IN");
    expect(
      within(rowFor("Grace")).getByTestId("member-status"),
    ).toHaveTextContent("MEMBERS$NEVER_SIGNED_IN");
    expect(within(rowFor("Ada")).getByText("ada")).toHaveAttribute(
      "href",
      "https://github.com/ada",
    );
    // Guest's access is fixed, and you cannot disable yourself.
    expect(
      within(rowFor("Guest")).queryByTestId("member-role-select"),
    ).toBeNull();
    // A write member turns Guest on and off like any member.
    expect(
      within(rowFor("Guest")).getByTestId("member-disable-button"),
    ).toBeEnabled();
    expect(
      within(rowFor("Ada")).getByTestId("member-disable-button"),
    ).toBeDisabled();
  });

  it("lets a write member change anyone's access, and shows the host's state after a refusal", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([ada, grace]);
    const update = vi
      .spyOn(membersService, "updateMember")
      .mockResolvedValueOnce({ ...grace, role: "read" })
      .mockRejectedValueOnce(
        new MembersServiceError("keep one", 409, "last_writer"),
      );
    const user = userEvent.setup();

    renderWithProviders(<MembersSettingsScreen />);
    await screen.findByTestId("members-table");

    await user.selectOptions(
      within(rowFor("Grace")).getByTestId("member-role-select"),
      "read",
    );
    expect(update).toHaveBeenCalledWith("m-grace", { role: "read" });

    // The host refuses to lower the last writer; the list is read again,
    // so the select goes back to what the host holds.
    const adaRole = within(rowFor("Ada")).getByTestId("member-role-select");
    await user.selectOptions(adaRole, "read");
    expect(update).toHaveBeenLastCalledWith("m-ada", { role: "read" });
    await waitFor(() => expect(adaRole).toHaveValue("write"));
  });

  it("disables a member and signs them out everywhere only after confirming", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([
      ada,
      { ...grace, signed_in: true },
    ]);
    const update = vi
      .spyOn(membersService, "updateMember")
      .mockResolvedValue({ ...grace, status: "disabled" });
    const revoke = vi
      .spyOn(membersService, "revokeMemberSessions")
      .mockResolvedValue(undefined);
    const user = userEvent.setup();

    renderWithProviders(<MembersSettingsScreen />);
    await screen.findByTestId("members-table");

    await user.click(
      within(rowFor("Grace")).getByTestId("member-disable-button"),
    );
    expect(update).not.toHaveBeenCalled();
    await user.click(screen.getByTestId("confirm-button"));
    expect(update).toHaveBeenCalledWith("m-grace", { status: "disabled" });

    await user.click(
      within(rowFor("Grace")).getByTestId("member-sign-out-button"),
    );
    await user.click(screen.getByTestId("confirm-button"));
    expect(revoke).toHaveBeenCalledWith("m-grace");
  });

  it("invites a GitHub user by login: confirm the person, then hand over the link once", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([ada]);
    const lookup = vi
      .spyOn(membersService, "lookupGitHubUser")
      .mockResolvedValue({
        id: 583231,
        login: "octocat",
        name: "The Octocat",
        avatar_url: "https://avatars.example/octocat",
        html_url: "https://github.com/octocat",
      });
    const create = vi.spyOn(membersService, "createInvite").mockResolvedValue({
      invite: {
        id: "i1",
        role: "write",
        for_provider: "github",
        for_subject: "583231",
        display: { login: "octocat" },
        expires_at: "2026-12-16T00:00:00Z",
        created_by: "m-ada",
        used_at: null,
      },
      url: "https://canvas.example/auth/sign-in#invite=s3cret",
    });
    const user = userEvent.setup();

    renderWithProviders(<MembersSettingsScreen />);
    await screen.findByTestId("invite-form");

    await user.type(screen.getByTestId("invite-github-login"), "@octocat");
    await user.click(screen.getByTestId("invite-github-lookup"));

    expect(lookup).toHaveBeenCalledWith("octocat");
    const person = await screen.findByTestId("invite-github-person");
    expect(within(person).getByText("The Octocat")).toBeInTheDocument();
    expect(
      within(person).getByTestId("invite-github-profile-link"),
    ).toHaveAttribute("href", "https://github.com/octocat");

    await user.selectOptions(screen.getByTestId("invite-role-select"), "write");
    await user.click(screen.getByTestId("invite-create-button"));

    // The invite names the numeric ID, which survives a rename.
    expect(create).toHaveBeenCalledWith({
      role: "write",
      for_provider: "github",
      for_subject: "583231",
      display: {
        login: "octocat",
        name: "The Octocat",
        avatar_url: "https://avatars.example/octocat",
      },
    });
    expect(await screen.findByTestId("invite-link-url")).toHaveValue(
      "https://canvas.example/auth/sign-in#invite=s3cret",
    );

    await user.click(screen.getByTestId("invite-link-done"));
    expect(screen.queryByTestId("invite-link-url")).toBeNull();
  });

  it("says so when GitHub has no such account", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([ada]);
    vi.spyOn(membersService, "lookupGitHubUser").mockResolvedValue(null);
    const user = userEvent.setup();

    renderWithProviders(<MembersSettingsScreen />);
    await user.type(
      await screen.findByTestId("invite-github-login"),
      "no-such-person",
    );
    await user.click(screen.getByTestId("invite-github-lookup"));

    expect(
      await screen.findByTestId("invite-github-not-found"),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("invite-create-button")).toBeNull();
  });

  it("looks the same name up again after a failed lookup", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([ada]);
    const lookup = vi
      .spyOn(membersService, "lookupGitHubUser")
      .mockRejectedValueOnce(new MembersServiceError("GitHub down", 502, ""))
      .mockResolvedValue({
        id: 583231,
        login: "octocat",
        name: "The Octocat",
        avatar_url: null,
        html_url: "https://github.com/octocat",
      });
    const user = userEvent.setup();

    renderWithProviders(<MembersSettingsScreen />);
    await user.type(
      await screen.findByTestId("invite-github-login"),
      "octocat",
    );
    await user.click(screen.getByTestId("invite-github-lookup"));
    expect(await screen.findByText("GitHub down")).toBeInTheDocument();

    await user.click(screen.getByTestId("invite-github-lookup"));

    expect(
      await screen.findByTestId("invite-github-person"),
    ).toBeInTheDocument();
    expect(lookup).toHaveBeenCalledTimes(2);
  });

  it("keeps the invite link when the provider is switched mid-creation", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([ada]);
    let answer: (value: { invite: never; url: string }) => void = () => {};
    vi.spyOn(membersService, "createInvite").mockReturnValue(
      new Promise((resolve) => {
        answer = resolve;
      }),
    );
    const user = userEvent.setup();

    renderWithProviders(<MembersSettingsScreen />);
    await user.click(await screen.findByTestId("invite-provider-google"));
    await user.type(
      screen.getByTestId("invite-google-email"),
      "lin@example.com",
    );
    await user.click(screen.getByTestId("invite-create-button"));

    // While the host creates it, nothing may drop its once-only answer.
    expect(screen.getByTestId("invite-provider-github")).toBeDisabled();
    answer({ invite: {} as never, url: "https://canvas.example/i#x" });

    expect(await screen.findByTestId("invite-link-url")).toHaveValue(
      "https://canvas.example/i#x",
    );
  });

  it("lists pending invites and revokes one after confirming", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([ada]);
    vi.spyOn(membersService, "listInvites").mockResolvedValue([
      {
        id: "i1",
        role: "read",
        for_provider: "google",
        for_subject: "lin@example.com",
        display: null,
        expires_at: "2026-12-16T00:00:00Z",
        created_by: "m-ada",
        used_at: null,
      },
    ]);
    const revoke = vi
      .spyOn(membersService, "revokeInvite")
      .mockResolvedValue(undefined);
    const user = userEvent.setup();

    renderWithProviders(<MembersSettingsScreen />);

    const invite = await screen.findByTestId("invite-item");
    expect(within(invite).getByText("lin@example.com")).toBeInTheDocument();
    await user.click(within(invite).getByTestId("invite-revoke-button"));
    await user.click(screen.getByTestId("confirm-button"));
    expect(revoke).toHaveBeenCalledWith("i1");
  });

  it("makes an agent with read or write access, lists it as a member, and shows its key once", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn(writer),
    );
    const grumpy = member({
      id: "agent:a1",
      display_name: "Grumpy",
      is_agent: true,
      signed_in: false,
    });
    vi.spyOn(membersService, "listMembers")
      .mockResolvedValueOnce([ada])
      .mockResolvedValue([ada, grumpy]);
    const create = vi
      .spyOn(membersService, "createAgent")
      .mockResolvedValue({ member: grumpy, secret: "ohk_secret" });
    const user = userEvent.setup();

    renderWithProviders(<MembersSettingsScreen />);

    expect(await screen.findByTestId("agent-keys-tagline")).toHaveTextContent(
      "KEYS$TAGLINE",
    );
    expect(screen.getByTestId("agent-key-create")).toBeDisabled();
    await user.type(screen.getByTestId("agent-key-name"), "Grumpy");
    await user.selectOptions(screen.getByTestId("agent-key-role"), "write");
    await user.click(screen.getByTestId("agent-key-create"));
    expect(create).toHaveBeenCalledWith({ name: "Grumpy", role: "write" });
    expect(await screen.findByTestId("agent-key-secret")).toHaveValue(
      "ohk_secret",
    );
    await user.click(screen.getByTestId("agent-key-done"));
    expect(screen.queryByTestId("agent-key-secret")).toBeNull();

    // The agent is a member: it is revoked by disabling it in the list.
    await waitFor(() => expect(rowFor("Grumpy")).toBeTruthy());
    expect(
      within(rowFor("Grumpy")).getByTestId("member-agent-tag"),
    ).toBeInTheDocument();
  });

  it("gives an agent's browser, even with write access, no controls and no keys", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn({
        ...writer,
        id: "agent:a1",
        display_name: "Grumpy",
        is_agent: true,
      }),
    );
    vi.spyOn(membersService, "listMembers").mockResolvedValue([ada]);
    const listInvites = vi.spyOn(membersService, "listInvites");

    renderWithProviders(<MembersSettingsScreen />);

    await screen.findByTestId("members-table");
    expect(screen.queryByTestId("member-disable-button")).toBeNull();
    expect(screen.queryByTestId("agent-keys")).toBeNull();
    expect(screen.queryByTestId("invite-form")).toBeNull();
    expect(listInvites).not.toHaveBeenCalled();
  });

  it("shows a read member the list with no controls and no invites", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue(
      signedIn({
        ...writer,
        id: "m-guest",
        role: "read",
        is_guest: true,
      }),
    );
    // The host sends read callers who is in and with which access only.
    vi.spyOn(membersService, "listMembers").mockResolvedValue(
      [ada, guest].map(({ id, display_name, avatar_url, role, is_guest }) => ({
        id,
        display_name,
        avatar_url,
        role,
        is_guest,
      })),
    );
    const listInvites = vi.spyOn(membersService, "listInvites");

    renderWithProviders(<MembersSettingsScreen />);

    await screen.findByTestId("members-table");
    expect(screen.getByTestId("members-read-only-note")).toBeInTheDocument();
    expect(screen.queryByTestId("member-role-select")).toBeNull();
    expect(screen.queryByTestId("member-disable-button")).toBeNull();
    expect(screen.queryByTestId("member-status")).toBeNull();
    expect(screen.getAllByTestId("member-role")[0]).toHaveTextContent(
      "MEMBERS$ROLE_WRITE",
    );
    expect(screen.queryByTestId("invite-form")).toBeNull();
    expect(listInvites).not.toHaveBeenCalled();
  });

  it("says the members could not be loaded when the host fails, not that sign-in is off", async () => {
    vi.spyOn(membersService, "getMemberSession").mockRejectedValue(
      new MembersServiceError("down", 503, ""),
    );

    renderWithProviders(<MembersSettingsScreen />);

    expect(await screen.findByTestId("members-unavailable")).toHaveTextContent(
      "MEMBERS$LOAD_FAILED",
    );
    expect(screen.getByRole("button", { name: "BUTTON$RETRY" })).toBeVisible();
    expect(screen.queryByTestId("members-not-available")).toBeNull();
  });

  it("explains that member sign-in is off on a Canvas without it", async () => {
    vi.spyOn(membersService, "getMemberSession").mockResolvedValue({
      signInAvailable: false,
      member: null,
    });
    const listMembers = vi.spyOn(membersService, "listMembers");

    renderWithProviders(<MembersSettingsScreen />);

    expect(
      await screen.findByTestId("members-not-available"),
    ).toBeInTheDocument();
    expect(listMembers).not.toHaveBeenCalled();
  });

  it("hides members, emails and controls at once when the host ends the session while the page is open", async () => {
    const session = vi
      .spyOn(membersService, "getMemberSession")
      .mockResolvedValue(signedIn(writer));
    const list = vi
      .spyOn(membersService, "listMembers")
      .mockResolvedValue([{ ...grace, email: "grace@example.com" }]);
    const client = renderWithClient();
    await screen.findByText("grace@example.com");

    // Signed out elsewhere: the next read is refused, and so is /auth/me.
    list.mockRejectedValue(
      new MembersServiceError("Sign in first.", 401, "unauthenticated"),
    );
    session.mockResolvedValue({ signInAvailable: true, member: null });
    await act(() =>
      client.refetchQueries({
        queryKey: MEMBERS_QUERY_KEYS.list,
      }),
    );

    expect(await screen.findByTestId("members-signed-out")).toBeVisible();
    expect(screen.queryByText("grace@example.com")).toBeNull();
    expect(screen.queryByTestId("member-role-select")).toBeNull();
    expect(screen.queryByTestId("invite-form")).toBeNull();
    expect(session.mock.calls.length).toBeGreaterThan(1);
  });

  it("drops writer details and controls when the role is lowered elsewhere", async () => {
    const session = vi
      .spyOn(membersService, "getMemberSession")
      .mockResolvedValue(signedIn(writer));
    vi.spyOn(membersService, "listMembers").mockResolvedValue([
      { ...grace, email: "grace@example.com" },
    ]);
    const invites = vi
      .spyOn(membersService, "listInvites")
      .mockResolvedValue([]);
    const client = renderWithClient();
    await screen.findByText("grace@example.com");

    // Lowered to read elsewhere: invites are refused; /auth/me says read.
    invites.mockRejectedValue(new MembersServiceError("No.", 403, "forbidden"));
    session.mockResolvedValue(signedIn({ ...writer, role: "read" }));
    await act(() =>
      client.refetchQueries({
        queryKey: MEMBERS_QUERY_KEYS.invites,
      }),
    );

    expect(await screen.findByTestId("members-read-only-note")).toBeVisible();
    expect(screen.queryByText("grace@example.com")).toBeNull();
    expect(screen.queryByTestId("member-role-select")).toBeNull();
    expect(screen.queryByTestId("invite-form")).toBeNull();
  });

  it("keeps writer data hidden when the list is refused and the session check then fails", async () => {
    const session = vi
      .spyOn(membersService, "getMemberSession")
      .mockResolvedValue(signedIn(writer));
    const list = vi
      .spyOn(membersService, "listMembers")
      .mockResolvedValue([{ ...grace, email: "grace@example.com" }]);
    const client = renderWithClient();
    await screen.findByText("grace@example.com");
    expect(screen.getByTestId("invite-form")).toBeVisible();

    // Refused, and the recheck of /auth/me does not answer: the cached
    // write session is not enough to show anything again.
    list.mockRejectedValue(new MembersServiceError("No.", 401, ""));
    session.mockRejectedValue(new MembersServiceError("down", 503, ""));
    await act(() =>
      client.refetchQueries({ queryKey: MEMBERS_QUERY_KEYS.list }),
    );

    expect(await screen.findByTestId("members-unavailable")).toBeVisible();
    expect(screen.queryByText("grace@example.com")).toBeNull();
    expect(screen.queryByTestId("member-role-select")).toBeNull();
    expect(screen.queryByTestId("invite-form")).toBeNull();
    expect(screen.queryByTestId("pending-invites")).toBeNull();

    // When the check answers again with the same member, the list is read
    // again and shown.
    list.mockResolvedValue([{ ...grace, email: "grace@example.com" }]);
    session.mockResolvedValue(signedIn(writer));
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "BUTTON$RETRY" }));
    expect(await screen.findByText("grace@example.com")).toBeVisible();
  });

  it("drops an open confirmation when the role is lowered meanwhile", async () => {
    const session = vi
      .spyOn(membersService, "getMemberSession")
      .mockResolvedValue(signedIn(writer));
    vi.spyOn(membersService, "listMembers").mockResolvedValue([ada, grace]);
    const update = vi.spyOn(membersService, "updateMember");
    const client = renderWithClient();
    await screen.findByTestId("members-table");
    await userEvent
      .setup()
      .click(within(rowFor("Grace")).getByTestId("member-disable-button"));
    expect(screen.getByTestId("confirmation-modal")).toBeVisible();

    // Lowered to read elsewhere while the question is open.
    session.mockResolvedValue(signedIn({ ...writer, role: "read" }));
    await act(() =>
      client.refetchQueries({ queryKey: MEMBERS_QUERY_KEYS.currentMember }),
    );

    expect(await screen.findByTestId("members-read-only-note")).toBeVisible();
    expect(screen.queryByTestId("confirmation-modal")).toBeNull();
    expect(update).not.toHaveBeenCalled();
  });
});
