/**
 * Files an MCP tool result links on its own server, downloaded as message attachments. The
 * download is the client's (`MCPService.downloadToolFile`, through the CORS proxy and the
 * configured headers); the attachment shapes and the file types are the app's.
 */

import type { MCPServerConfig } from '@ggml-org/llama-mcp';
import { AttachmentType, MimeTypePrefix, MimeTypeVideo } from '#lib/enums/index.ts';
import { MCPService } from '#lib/extensions/mcp/client.ts';
import {
	MCP_TOOL_FILE_DEFAULT_MIME,
	MCP_TOOL_FILE_MAX_BYTES,
	MCP_TOOL_VIDEO_MAX_BYTES
} from '#lib/extensions/mcp/constants/index.ts';
import { getMcpToolFileMimeType, getMcpToolVideoMimeType } from '#lib/extensions/mcp/utils.ts';
import type {
	DatabaseMessageExtraBinaryFile,
	DatabaseMessageExtraVideoFile
} from '#lib/types/database.js';
import { readBlobAsBase64 } from '#lib/utils/data-url.ts';

/** Download any file that a tool result links on its server, to keep it for the user to save. */
export async function fetchToolFile(
	config: MCPServerConfig,
	url: string,
	signal?: AbortSignal
): Promise<DatabaseMessageExtraBinaryFile> {
	const file = await MCPService.downloadToolFile(config, url, MCP_TOOL_FILE_MAX_BYTES, signal);

	return {
		base64Data: await readBlobAsBase64(file.blob),
		// a generic Content-Type says less than the file's own extension
		mimeType:
			file.contentType && file.contentType !== MCP_TOOL_FILE_DEFAULT_MIME
				? file.contentType
				: getMcpToolFileMimeType(file.target),
		name: file.name,
		size: file.size,
		type: AttachmentType.FILE
	};
}

/** Download a video file that a tool result links on its server. */
export async function fetchToolVideo(
	config: MCPServerConfig,
	url: string,
	signal?: AbortSignal
): Promise<DatabaseMessageExtraVideoFile> {
	const file = await MCPService.downloadToolFile(config, url, MCP_TOOL_VIDEO_MAX_BYTES, signal);

	return {
		base64Data: await readBlobAsBase64(file.blob),
		mimeType: file.contentType.startsWith(MimeTypePrefix.VIDEO)
			? file.contentType
			: (getMcpToolVideoMimeType(file.target) ?? MimeTypeVideo.WEBM),
		name: file.name,
		size: file.size,
		type: AttachmentType.VIDEO
	};
}
