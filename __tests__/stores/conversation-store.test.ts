import { beforeEach, describe, expect, it, vi } from "vitest";

let useConversationStore: (typeof import("#/stores/conversation-store"))["useConversationStore"];

const defaultConversationState: {
  selectedTab: "files";
  unpinnedTabs: string[];
  conversationMode: "code" | "plan";
} = {
  selectedTab: "files" as const,
  unpinnedTabs: [] as string[],
  conversationMode: "code" as const,
};

const mockGetConversationState = vi.fn(
  (_id: string) => defaultConversationState,
);
const mockSetConversationState = vi.fn();

vi.mock("#/utils/conversation-local-storage", () => ({
  getConversationState: (id: string) => mockGetConversationState(id),
  setConversationState: (id: string, updates: object) =>
    mockSetConversationState(id, updates),
}));

const CONV_ID = "conv-test-1";

describe("conversation store", () => {
  beforeEach(async () => {
    vi.clearAllMocks();
    mockGetConversationState.mockReturnValue(defaultConversationState);
    Object.defineProperty(window, "location", {
      value: { pathname: `/conversations/${CONV_ID}` },
      writable: true,
    });
    vi.resetModules();
    ({ useConversationStore } = await import("#/stores/conversation-store"));
  });

  it("starts with the complete transient state reset", () => {
    expect(useConversationStore.getState()).toMatchObject({
      isRightPanelShown: false,
      selectedTab: "files",
      images: [],
      files: [],
      imagesMarkedUploadAsFile: [],
      pastedImageNames: [],
      loadingFiles: [],
      loadingImages: [],
      messageToSend: null,
      messageRestoreIfEmpty: null,
      shouldShownAgentLoading: false,
      submittedMessage: null,
      shouldHideSuggestions: false,
      hasRightPanelToggled: false,
      planContent: null,
      conversationMode: "code",
      subConversationTaskId: null,
    });
  });

  describe("setConversationMode", () => {
    it("updates store state and persists via setConversationState when conversation ID is in location", () => {
      useConversationStore.getState().setConversationMode("plan");

      expect(useConversationStore.getState().conversationMode).toBe("plan");
      expect(mockSetConversationState).toHaveBeenCalledWith(CONV_ID, {
        conversationMode: "plan",
      });
    });
  });

  describe("imagesMarkedUploadAsFile", () => {
    it("toggles the same image on and off", () => {
      const image = new File(["x"], "paste.png", { type: "image/png" });
      const store = useConversationStore.getState();
      store.addImages([image]);

      store.toggleImageUploadAsFile(image);
      expect(
        useConversationStore.getState().imagesMarkedUploadAsFile,
      ).toContain(image);

      store.toggleImageUploadAsFile(image);
      expect(useConversationStore.getState().imagesMarkedUploadAsFile).toEqual(
        [],
      );
    });

    it("keeps a selection made during loading only for a successful read", () => {
      const ready = new File(["a"], "image.png");
      const failed = new File(["b"], "image.png");
      const store = useConversationStore.getState();
      store.addImageLoading(ready);
      store.addImageLoading(failed);
      store.toggleImageUploadAsFile(ready);
      store.toggleImageUploadAsFile(failed);

      store.addImages([ready]);
      store.removeImageLoading(ready);
      expect(useConversationStore.getState().loadingImages).toContain(failed);
      store.removeImageLoading(failed);

      const { imagesMarkedUploadAsFile } = useConversationStore.getState();
      expect(imagesMarkedUploadAsFile).toHaveLength(1);
      expect(imagesMarkedUploadAsFile[0]).toBe(ready);
    });
  });

  describe("pastedImageNames", () => {
    it("tracks attached image names", () => {
      useConversationStore.getState().markImagesAsPasted(["shot.png"]);
      expect(useConversationStore.getState().pastedImageNames).toEqual([
        "shot.png",
      ]);
    });

    it("clears a pasted name only when its last image is removed", () => {
      const first = new File(["x"], "shot.png", { type: "image/png" });
      const second = new File(["y"], "shot.png", { type: "image/png" });
      const store = useConversationStore.getState();
      store.addImages([first, second]);
      store.markImagesAsPasted([first.name, second.name]);
      store.toggleImageUploadAsFile(first);

      store.removeImage(0);
      expect(useConversationStore.getState().pastedImageNames).toEqual([
        "shot.png",
      ]);
      expect(useConversationStore.getState().imagesMarkedUploadAsFile).toEqual(
        [],
      );

      store.removeImage(0);
      expect(useConversationStore.getState().pastedImageNames).toEqual([]);
    });
  });

  describe("resetConversationState", () => {
    it("sets conversationMode from getConversationState", () => {
      useConversationStore.setState({ conversationMode: "plan" });
      mockGetConversationState.mockReturnValue({
        selectedTab: "files",
        unpinnedTabs: [],
        conversationMode: "code",
      });

      useConversationStore.getState().resetConversationState();

      expect(useConversationStore.getState().conversationMode).toBe("code");
      expect(mockGetConversationState).toHaveBeenCalledWith(CONV_ID);
    });
  });

  it("updates the panel, tab, loading, and suggestion flags", () => {
    const store = useConversationStore.getState();
    store.setIsRightPanelShown(true);
    store.setSelectedTab("terminal");
    store.setShouldShownAgentLoading(true);
    store.setShouldHideSuggestions(true);
    store.setHasRightPanelToggled(true);

    expect(useConversationStore.getState()).toMatchObject({
      isRightPanelShown: true,
      selectedTab: "terminal",
      shouldShownAgentLoading: true,
      shouldHideSuggestions: true,
      hasRightPanelToggled: true,
    });
  });

  it("appends and removes files and images while preserving unrelated entries", () => {
    const firstImage = new File(["a"], "first.png", { type: "image/png" });
    const secondImage = new File(["b"], "second.png", { type: "image/png" });
    const firstFile = new File(["a"], "first.txt");
    const secondFile = new File(["b"], "second.txt");
    const store = useConversationStore.getState();

    store.addImages([firstImage]);
    store.addImages([secondImage]);
    store.addFiles([firstFile]);
    store.addFiles([secondFile]);
    store.markImagesAsPasted(["first.png", "first.png", "second.png"]);
    store.toggleImageUploadAsFile(firstImage);
    store.toggleImageUploadAsFile(secondImage);
    store.removeImage(99);
    expect(useConversationStore.getState()).toMatchObject({
      images: [firstImage, secondImage],
      imagesMarkedUploadAsFile: [firstImage, secondImage],
      pastedImageNames: ["first.png", "second.png"],
    });

    store.removeImage(0);
    store.removeFile(0);
    expect(useConversationStore.getState()).toMatchObject({
      images: [secondImage],
      files: [secondFile],
      imagesMarkedUploadAsFile: [secondImage],
      pastedImageNames: ["second.png"],
    });

    store.removeFile(99);
    expect(useConversationStore.getState().files).toEqual([secondFile]);
    store.clearImages();
    store.clearFiles();
    expect(useConversationStore.getState()).toMatchObject({
      images: [],
      files: [],
      imagesMarkedUploadAsFile: [],
    });
  });

  it("deduplicates and removes file and image loading indicators", () => {
    const store = useConversationStore.getState();
    store.addFileLoading("one.txt");
    store.addFileLoading("one.txt");
    store.addFileLoading("two.txt");
    const first = new File([], "one.png");
    const second = new File([], "two.png");
    store.addImageLoading(first);
    store.addImageLoading(first);
    store.addImageLoading(second);
    store.toggleImageUploadAsFile(second);

    expect(useConversationStore.getState()).toMatchObject({
      loadingFiles: ["one.txt", "two.txt"],
      loadingImages: [first, second],
    });

    store.removeFileLoading("one.txt");
    store.removeImageLoading(first);
    expect(useConversationStore.getState()).toMatchObject({
      loadingFiles: ["two.txt"],
      loadingImages: [second],
    });

    store.clearAllLoading();
    expect(useConversationStore.getState()).toMatchObject({
      imagesMarkedUploadAsFile: [],
      loadingFiles: [],
      loadingImages: [],
    });
  });

  it("clears every attachment and loading collection together", () => {
    const image = new File(["a"], "one.png", { type: "image/png" });
    const file = new File(["a"], "one.txt");
    const store = useConversationStore.getState();
    store.addImages([image]);
    store.addFiles([file]);
    store.toggleImageUploadAsFile(image);
    store.markImagesAsPasted(["one.png"]);
    store.addFileLoading("one.txt");
    store.addImageLoading(image);

    store.clearAllFiles();

    expect(useConversationStore.getState()).toMatchObject({
      images: [],
      files: [],
      imagesMarkedUploadAsFile: [],
      pastedImageNames: [],
      loadingFiles: [],
      loadingImages: [],
    });
  });

  it("creates and consumes timestamped send and restore requests", () => {
    vi.spyOn(Date, "now").mockReturnValueOnce(100).mockReturnValueOnce(200);
    const store = useConversationStore.getState();
    store.setMessageToSend("send me");
    store.restoreMessageToInputIfEmpty("restore me");
    expect(useConversationStore.getState()).toMatchObject({
      messageToSend: {
        text: "send me",
        timestamp: 100,
        target: "conversation",
      },
      messageRestoreIfEmpty: { text: "restore me", timestamp: 200 },
    });

    store.clearMessageToSend();
    store.clearMessageRestoreIfEmpty();
    expect(useConversationStore.getState()).toMatchObject({
      messageToSend: null,
      messageRestoreIfEmpty: null,
    });
  });

  it("updates submitted, task, plan, and conversation-mode state without a route id", () => {
    Object.defineProperty(window, "location", {
      value: { pathname: "/" },
      writable: true,
    });
    const store = useConversationStore.getState();
    store.setSubmittedMessage("submitted");
    store.setSubConversationTaskId("task-1");
    store.setPlanContent("# Plan");
    store.setConversationMode("plan");

    expect(useConversationStore.getState()).toMatchObject({
      submittedMessage: "submitted",
      subConversationTaskId: "task-1",
      planContent: "# Plan",
      conversationMode: "plan",
    });
    expect(mockSetConversationState).not.toHaveBeenCalled();

    store.setSubmittedMessage(null);
    store.setSubConversationTaskId(null);
    store.setPlanContent(null);
    expect(useConversationStore.getState()).toMatchObject({
      submittedMessage: null,
      subConversationTaskId: null,
      planContent: null,
    });
  });

  it("resets transient conversation planning state from persisted mode", () => {
    mockGetConversationState.mockReturnValue({
      selectedTab: "files",
      unpinnedTabs: [],
      conversationMode: "plan",
    });
    useConversationStore.setState({
      shouldHideSuggestions: true,
      subConversationTaskId: "task",
      planContent: "plan",
    });

    useConversationStore.getState().resetConversationState();

    expect(useConversationStore.getState()).toMatchObject({
      shouldHideSuggestions: false,
      conversationMode: "plan",
      subConversationTaskId: null,
      planContent: null,
    });
  });

  it.each([
    [
      "setIsRightPanelShown",
      () => useConversationStore.getState().setIsRightPanelShown(true),
    ],
    ["clearImages", () => useConversationStore.getState().clearImages()],
    ["clearAllFiles", () => useConversationStore.getState().clearAllFiles()],
    [
      "clearAllLoading",
      () => useConversationStore.getState().clearAllLoading(),
    ],
    [
      "setMessageToSend",
      () => useConversationStore.getState().setMessageToSend("message"),
    ],
    [
      "clearMessageToSend",
      () => useConversationStore.getState().clearMessageToSend(),
    ],
    [
      "setSubmittedMessage",
      () => useConversationStore.getState().setSubmittedMessage("message"),
    ],
    [
      "resetConversationState",
      () => useConversationStore.getState().resetConversationState(),
    ],
  ])("%s preserves unrelated store state and actions", (_name, update) => {
    useConversationStore.setState({ selectedTab: "planner" });

    update();

    expect(useConversationStore.getState().selectedTab).toBe("planner");
    expect(useConversationStore.getState().setSelectedTab).toEqual(
      expect.any(Function),
    );
  });

  it("initializes safely without window and keeps mode changes in memory", async () => {
    vi.resetModules();
    vi.stubGlobal("window", undefined);

    const serverModule = await import("#/stores/conversation-store");
    expect(serverModule.useConversationStore.getState().conversationMode).toBe(
      "code",
    );
    serverModule.useConversationStore.getState().setConversationMode("plan");
    expect(serverModule.useConversationStore.getState().conversationMode).toBe(
      "plan",
    );
    expect(mockSetConversationState).not.toHaveBeenCalled();

    vi.unstubAllGlobals();
    vi.resetModules();
  });

  it("initializes code mode without reading persistence when the route has no id", async () => {
    Object.defineProperty(window, "location", {
      value: { pathname: "/" },
      writable: true,
    });
    mockGetConversationState.mockClear();
    vi.resetModules();

    const freshModule = await import("#/stores/conversation-store");

    expect(freshModule.useConversationStore.getState().conversationMode).toBe(
      "code",
    );
    expect(mockGetConversationState).not.toHaveBeenCalled();
  });

  it("initializes a fresh module from persisted conversation mode", async () => {
    mockGetConversationState.mockReturnValue({
      selectedTab: "files",
      unpinnedTabs: [],
      conversationMode: "plan",
    });
    Object.defineProperty(window, "location", {
      value: { pathname: "/conversations/loaded-id/details" },
      writable: true,
    });
    vi.resetModules();

    const loadedModule = await import("#/stores/conversation-store");

    expect(loadedModule.useConversationStore.getState().conversationMode).toBe(
      "plan",
    );
    expect(mockGetConversationState).toHaveBeenCalledWith("loaded-id");
    vi.resetModules();
  });
});
