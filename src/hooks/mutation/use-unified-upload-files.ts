import { useMutation } from "@tanstack/react-query";
import {
  FileUploadProgressHandler,
  uploadFilesToConversation,
} from "#/api/conversation-file-upload.api";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { FileUploadSuccessResponse } from "#/api/open-hands.types";

interface UnifiedUploadFilesVariables {
  conversationId: string;
  files: File[];
  onFileProgress?: FileUploadProgressHandler;
}

/**
 * Uploads files for the active conversation (local agent-server or cloud runtime).
 */
export const useUnifiedUploadFiles = () => {
  const { data: conversation } = useActiveConversation();

  return useMutation({
    mutationKey: ["unified-upload-files"],
    mutationFn: async (
      variables: UnifiedUploadFilesVariables,
    ): Promise<FileUploadSuccessResponse> => {
      const { conversationId, files, onFileProgress } = variables;
      return uploadFilesToConversation(conversationId, files, conversation, {
        onFileProgress,
      });
    },
    meta: {
      disableToast: true,
    },
  });
};
