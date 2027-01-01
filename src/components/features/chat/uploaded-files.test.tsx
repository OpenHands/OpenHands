import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { UploadedFiles } from "./uploaded-files";
import { useConversationStore } from "#/stores/conversation-store";

vi.mock("./uploaded-file", () => ({
  UploadedFile: ({
    file,
    onRemove,
    isLoading,
  }: {
    file: File;
    onRemove: () => void;
    isLoading: boolean;
  }) => (
    <button
      type="button"
      data-testid="uploaded-file"
      data-name={file.name}
      data-loading={String(isLoading)}
      data-size={String(file.size)}
      onClick={onRemove}
    >
      {file.name}
    </button>
  ),
}));

vi.mock("./uploaded-image", () => ({
  UploadedImage: ({
    image,
    onRemove,
    isLoading,
    showUploadAsFileToggle,
    uploadAsFileActive,
    onToggleUploadAsFile,
  }: {
    image: File;
    onRemove: () => void;
    isLoading: boolean;
    showUploadAsFileToggle: boolean;
    uploadAsFileActive: boolean;
    onToggleUploadAsFile: () => void;
  }) => (
    <section
      data-testid="uploaded-image"
      data-name={image.name}
      data-loading={String(isLoading)}
      data-size={String(image.size)}
      data-show-toggle={String(showUploadAsFileToggle)}
      data-upload-as-file={String(uploadAsFileActive)}
    >
      {/* eslint-disable-next-line i18next/no-literal-string */}
      <button type="button" onClick={onRemove}>
        remove {image.name}
      </button>
      {/* eslint-disable-next-line i18next/no-literal-string */}
      <button type="button" onClick={onToggleUploadAsFile}>
        toggle {image.name}
      </button>
    </section>
  ),
}));

const setStore = useConversationStore.setState;

beforeEach(() => {
  useConversationStore.getState().clearAllFiles();
});

describe("UploadedFiles", () => {
  it("renders nothing while there are no uploaded or loading items", () => {
    const { container } = render(<UploadedFiles />);

    expect(container).toBeEmptyDOMElement();
  });

  it.each([
    [
      "an uploaded image",
      () => setStore({ images: [new File([], "image.png")] }),
      "uploaded-image",
    ],
    [
      "an uploaded file",
      () => setStore({ files: [new File([], "notes.txt")] }),
      "uploaded-file",
    ],
    [
      "a loading file",
      () => setStore({ loadingFiles: ["processing.txt"] }),
      "uploaded-file",
    ],
    [
      "a loading image",
      () => setStore({ loadingImages: [new File([], "generating.png")] }),
      "uploaded-image",
    ],
  ])("renders when its only item is %s", (_label, arrange, testId) => {
    arrange();

    render(<UploadedFiles />);

    expect(screen.getByTestId(testId)).toBeInTheDocument();
  });

  it("renders regular and loading files with their exact loading state", () => {
    setStore({
      files: [new File(["ready"], "ready.txt"), new File([], "pending.txt")],
      loadingFiles: ["pending.txt", "processing.txt"],
    });

    render(<UploadedFiles />);

    expect(screen.getAllByTestId("uploaded-file")).toHaveLength(4);
    expect(screen.getByText("ready.txt")).toHaveAttribute(
      "data-loading",
      "false",
    );
    expect(screen.getAllByText("pending.txt")[0]).toHaveAttribute(
      "data-loading",
      "true",
    );
    expect(screen.getByText("processing.txt")).toHaveAttribute(
      "data-loading",
      "true",
    );
    expect(screen.getByText("processing.txt")).toHaveAttribute(
      "data-size",
      "0",
    );
  });

  it("removes uploaded files by index but keeps loading placeholders inert", () => {
    setStore({
      files: [new File([], "first.txt"), new File([], "second.txt")],
      loadingFiles: ["processing.txt"],
    });

    render(<UploadedFiles />);
    fireEvent.click(screen.getByText("processing.txt"));
    fireEvent.click(screen.getByText("second.txt"));
    expect(screen.getByText("first.txt")).toBeInTheDocument();
    expect(screen.queryByText("second.txt")).not.toBeInTheDocument();

    fireEvent.click(screen.getByText("first.txt"));
    expect(screen.queryByText("first.txt")).not.toBeInTheDocument();
    expect(screen.getByText("processing.txt")).toBeInTheDocument();
  });

  it("keeps the selected upload mode when a same-named image is removed", () => {
    const first = new File(["a"], "image.png", { type: "image/png" });
    const second = new File(["b"], "image.png", { type: "image/png" });
    setStore({ images: [first, second] });
    render(<UploadedFiles />);

    fireEvent.click(screen.getAllByText("toggle image.png")[1]);

    const images = screen.getAllByTestId("uploaded-image");
    expect(images[0]).toHaveAttribute("data-upload-as-file", "false");
    expect(images[1]).toHaveAttribute("data-upload-as-file", "true");

    fireEvent.click(screen.getAllByText("remove image.png")[0]);
    expect(screen.getByTestId("uploaded-image")).toHaveAttribute(
      "data-upload-as-file",
      "true",
    );
  });

  it("renders image status and forwards remove and toggle actions", () => {
    const diagram = new File([], "diagram.png");
    const photo = new File([], "photo.jpg");
    const pending = new File([], "generating.png");
    setStore({
      images: [diagram, photo],
      loadingImages: [photo, pending],
      imagesMarkedUploadAsFile: [diagram, pending],
    });

    render(<UploadedFiles />);

    const images = screen.getAllByTestId("uploaded-image");
    expect(images).toHaveLength(4);
    expect(images[0]).toHaveAttribute("data-name", "diagram.png");
    expect(images[0]).toHaveAttribute("data-loading", "false");
    expect(images[0]).toHaveAttribute("data-show-toggle", "true");
    expect(images[0]).toHaveAttribute("data-upload-as-file", "true");
    expect(images[1]).toHaveAttribute("data-name", "photo.jpg");
    expect(images[1]).toHaveAttribute("data-loading", "true");
    expect(images[1]).toHaveAttribute("data-upload-as-file", "false");
    expect(images[3]).toHaveAttribute("data-name", "generating.png");
    expect(images[3]).toHaveAttribute("data-loading", "true");
    expect(images[3]).toHaveAttribute("data-size", "0");
    expect(images[3]).toHaveAttribute("data-upload-as-file", "true");

    fireEvent.click(screen.getByText("toggle diagram.png"));
    expect(useConversationStore.getState().imagesMarkedUploadAsFile[0]).toBe(
      pending,
    );
    fireEvent.click(screen.getByText("toggle generating.png"));
    expect(useConversationStore.getState().imagesMarkedUploadAsFile).toEqual(
      [],
    );

    fireEvent.click(screen.getByText("remove generating.png"));
    fireEvent.click(screen.getAllByText("remove photo.jpg")[0]);
    expect(useConversationStore.getState().images[0]).toBe(diagram);
    fireEvent.click(screen.getByText("remove diagram.png"));
    expect(useConversationStore.getState().images).toEqual([]);
    expect(screen.getByText("remove generating.png")).toBeInTheDocument();
  });

  it("renders every collection without React key collisions", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    setStore({
      files: [new File([], "first.txt"), new File([], "second.txt")],
      loadingFiles: ["loading-one.txt", "loading-two.txt"],
      images: [new File([], "first.png"), new File([], "second.png")],
      loadingImages: [
        new File([], "loading-one.png"),
        new File([], "loading-two.png"),
      ],
    });

    try {
      render(<UploadedFiles />);

      expect(screen.getAllByTestId("uploaded-file")).toHaveLength(4);
      expect(screen.getAllByTestId("uploaded-image")).toHaveLength(4);
      expect(errorSpy).not.toHaveBeenCalled();
    } finally {
      errorSpy.mockRestore();
    }
  });
});
