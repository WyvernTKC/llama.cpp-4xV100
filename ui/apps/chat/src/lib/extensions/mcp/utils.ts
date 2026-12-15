import { isValidMcpIconUri, MCPLogLevel } from '@ggml-org/llama-mcp';
import AlertTriangle from '@lucide/svelte/icons/alert-triangle';
import Code from '@lucide/svelte/icons/code';
import Database from '@lucide/svelte/icons/database';
import File from '@lucide/svelte/icons/file';
import FileText from '@lucide/svelte/icons/file-text';
import Image from '@lucide/svelte/icons/image';
import Info from '@lucide/svelte/icons/info';
import XCircle from '@lucide/svelte/icons/x-circle';
import {
	BASE64_WHITESPACE_REGEX,
	MIME_TYPE_SUBSTRINGS,
	PATH_SEPARATOR,
	URI_PATTERNS
} from '#lib/constants/index.ts';
import { MimeTypePrefix, MimeTypeText } from '#lib/enums/index.ts';
import {
	CODE_FILE_EXTENSION_REGEX,
	DEFAULT_RESOURCE_FILENAME,
	DISPLAY_NAME_SEPARATOR_REGEX,
	FILE_EXTENSION_REGEX,
	IMAGE_FILE_EXTENSION_REGEX,
	MCP_PROGRESS_META_KEY,
	MCP_PROGRESS_PREVIEW_MAX_BASE64_CHARS,
	MCP_PROGRESS_PREVIEW_MIME_TYPES,
	MCP_TOOL_FILE_DEFAULT_MIME,
	MCP_TOOL_FILE_EXTENSION_TO_MIME,
	MCP_TOOL_FILE_MAX_COUNT,
	MCP_TOOL_FILE_PATH_PREFIX,
	MCP_TOOL_RESULT_URL_REGEX,
	MCP_TOOL_VIDEO_EXTENSION_TO_MIME,
	MCP_TOOL_VIDEO_MAX_COUNT,
	PROTOCOL_PREFIX_REGEX,
	TEXT_FILE_EXTENSION_REGEX
} from '#lib/extensions/mcp/constants/index.ts';
import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
import type { HealthCheckState, MCPResourceInfo } from '#lib/extensions/mcp/types.ts';
import type { MimeTypeUnion } from '#lib/types/common.js';
import type {
	MCPProgressNotification,
	MCPServerDisplayInfo,
	MCPToolCallProgress
} from '#lib/types/index.ts';
import { createBase64DataUrl } from '#lib/utils/data-url.ts';
import { extractRootDomain } from '#lib/utils/index.ts';
import type { Component } from 'svelte';

/**
 * Get the appropriate icon component for a log level
 *
 * @param level - MCP log level
 * @returns Lucide icon component
 */
export function getMcpLogLevelIcon(level: MCPLogLevel): Component {
	switch (level) {
		case MCPLogLevel.ERROR:
			return XCircle;
		case MCPLogLevel.WARN:
			return AlertTriangle;
		default:
			return Info;
	}
}

/**
 * Get the appropriate CSS class for a log level
 *
 * @param level - MCP log level
 * @returns Tailwind CSS class string
 */
export function getMcpLogLevelClass(level: MCPLogLevel): string {
	switch (level) {
		case MCPLogLevel.ERROR:
			return 'text-destructive';
		case MCPLogLevel.WARN:
			return 'text-yellow-600 dark:text-yellow-500';
		default:
			return 'text-muted-foreground';
	}
}

/**
 * Check if a MIME type represents an image.
 *
 * @param mimeType - The MIME type to check
 * @returns True if the MIME type starts with 'image/'
 */
export function isImageMimeType(mimeType?: MimeTypeUnion): boolean {
	return mimeType?.startsWith(MimeTypePrefix.IMAGE) ?? false;
}

/**
 * Parse a resource URI into path segments, stripping the protocol prefix.
 *
 * @param uri - The resource URI to parse
 * @returns Array of non-empty path segments
 */
export function parseResourcePath(uri: string): string[] {
	try {
		const withoutProtocol = uri.replace(PROTOCOL_PREFIX_REGEX, '');

		return withoutProtocol.split(PATH_SEPARATOR).filter((p) => p.length > 0);
	} catch {
		return [uri];
	}
}

/**
 * Convert a path part into a human-readable display name.
 * Strips file extensions and converts kebab-case/snake_case to Title Case.
 *
 * @param pathPart - The path segment to convert
 * @returns Human-readable display name
 */
export function getDisplayName(pathPart: string): string {
	const withoutExt = pathPart.replace(FILE_EXTENSION_REGEX, '');

	return withoutExt
		.split(DISPLAY_NAME_SEPARATOR_REGEX)
		.map((word) => word.charAt(0).toUpperCase() + word.slice(1))
		.join(' ');
}

/**
 * Get the display name from a resource, extracting the last path segment from the URI.
 *
 * @param resource - The MCP resource info
 * @returns Display name string
 */
export function getResourceDisplayName(resource: MCPResourceInfo): string {
	try {
		const parts = parseResourcePath(resource.uri);

		return parts[parts.length - 1] || resource.name || resource.uri;
	} catch {
		return resource.name || resource.uri;
	}
}

/**
 * Determine if a MIME type and/or URI represents code content.
 *
 * @param mimeType - Optional MIME type string
 * @param uri - Optional URI string
 * @returns True if the content is code
 */
export function isCodeResource(mimeType?: MimeTypeUnion, uri?: string): boolean {
	const mime = mimeType?.toLowerCase() || '';
	const u = uri?.toLowerCase() || '';

	return (
		mime.includes(MIME_TYPE_SUBSTRINGS.JSON) ||
		mime.includes(MIME_TYPE_SUBSTRINGS.JAVASCRIPT) ||
		mime.includes(MIME_TYPE_SUBSTRINGS.TYPESCRIPT) ||
		CODE_FILE_EXTENSION_REGEX.test(u)
	);
}

/**
 * Determine if a MIME type and/or URI represents image content.
 *
 * @param mimeType - Optional MIME type string
 * @param uri - Optional URI string
 * @returns True if the content is an image
 */
export function isImageResource(mimeType?: MimeTypeUnion, uri?: string): boolean {
	const mime = mimeType?.toLowerCase() || '';
	const u = uri?.toLowerCase() || '';

	return mime.startsWith(MimeTypePrefix.IMAGE) || IMAGE_FILE_EXTENSION_REGEX.test(u);
}

/**
 * Get the appropriate Lucide icon component for an MCP resource based on its MIME type and URI.
 *
 * @param mimeType - Optional MIME type of the resource
 * @param uri - Optional URI of the resource
 * @returns Lucide icon component
 */
export function getResourceIcon(mimeType?: MimeTypeUnion, uri?: string): Component {
	const mime = mimeType?.toLowerCase() || '';
	const u = uri?.toLowerCase() || '';

	if (mime.startsWith(MimeTypePrefix.IMAGE) || IMAGE_FILE_EXTENSION_REGEX.test(u)) {
		return Image;
	}

	if (
		mime.includes(MIME_TYPE_SUBSTRINGS.JSON) ||
		mime.includes(MIME_TYPE_SUBSTRINGS.JAVASCRIPT) ||
		mime.includes(MIME_TYPE_SUBSTRINGS.TYPESCRIPT) ||
		CODE_FILE_EXTENSION_REGEX.test(u)
	) {
		return Code;
	}

	if (mime.includes(MimeTypePrefix.TEXT) || TEXT_FILE_EXTENSION_REGEX.test(u)) {
		return FileText;
	}

	if (u.includes(URI_PATTERNS.DATABASE_KEYWORD) || u.includes(URI_PATTERNS.DATABASE_SCHEME)) {
		return Database;
	}

	return File;
}

/**
 * Trigger a file download from text content.
 *
 * @param text - The text content to download
 * @param mimeType - MIME type for the blob
 * @param filename - Suggested filename
 */
export function downloadResourceContent(
	text: string,
	mimeType: MimeTypeUnion = MimeTypeText.PLAIN,
	filename: string = DEFAULT_RESOURCE_FILENAME
): void {
	const blob = new Blob([text], { type: mimeType });
	const url = URL.createObjectURL(blob);
	const a = document.createElement('a');

	a.href = url;
	a.download = filename;
	document.body.appendChild(a);
	a.click();
	document.body.removeChild(a);
	URL.revokeObjectURL(url);
}

/**
 * Construct a fallback favicon URL from the MCP server URL.
 * e.g. https://mcp.example.com/sse -> https://example.com/favicon.ico
 */
export function getMcpServerFaviconFallback(serverUrl: string): string | null {
	try {
		const url = new URL(serverUrl);
		const rootDomain = extractRootDomain(url);

		if (!rootDomain) return null;

		const origin = `${url.protocol}//${rootDomain}`;
		const candidates = ['favicon.ico', 'favicon.png'];

		for (const path of candidates) {
			const faviconUrl = `${origin}/${path}`;

			if (isValidMcpIconUri(faviconUrl)) {
				return faviconUrl;
			}
		}
	} catch {
		// Invalid URL, return null
	}

	return null;
}

/**
 * Resolves the raw label for a server: user-defined display name first,
 * then server-reported title or name when the health check succeeded,
 * then the configured name (admin baseline or legacy data), then URL.
 */
function getMcpServerBaseLabel(
	server: MCPServerDisplayInfo,
	healthState?: HealthCheckState
): string {
	if (server.displayName) return server.displayName;

	if (healthState?.status === HealthCheckStatus.SUCCESS)
		return (
			healthState.serverInfo?.title || healthState.serverInfo?.name || server.name || server.url
		);

	return server.name || server.url;
}

/**
 * Returns the display label for a server, suffixed with a positional
 * counter when several configured servers resolve to the same base label
 * (e.g. two endpoints of the same host reporting an identical name).
 * Numbering follows config order, so it is stable across renders.
 */
export function getMcpServerLabel(
	server: MCPServerDisplayInfo,
	servers: MCPServerDisplayInfo[],
	healthChecks: Record<string, HealthCheckState>
): string {
	const label = getMcpServerBaseLabel(server, healthChecks[server.id]);
	const twins = servers.filter((s) => getMcpServerBaseLabel(s, healthChecks[s.id]) === label);

	if (twins.length < 2) return label;

	const position = twins.findIndex((s) => s.id === server.id);

	return position < 0 ? label : `${label} (${position + 1})`;
}

function parseMcpProgressPreview(meta: Record<string, unknown> | undefined): string | undefined {
	const state = meta?.[MCP_PROGRESS_META_KEY] as
		| { preview?: { data?: unknown; mime_type?: unknown } }
		| undefined;
	const preview = state?.preview;

	if (typeof preview?.data !== 'string' || typeof preview.mime_type !== 'string') return undefined;

	if (!MCP_PROGRESS_PREVIEW_MIME_TYPES.has(preview.mime_type)) return undefined;

	if (preview.data.length > MCP_PROGRESS_PREVIEW_MAX_BASE64_CHARS) return undefined;

	return createBase64DataUrl(preview.mime_type, preview.data.replace(BASE64_WHITESPACE_REGEX, ''));
}

/**
 * Folds an MCP progress notification into the live state of its tool call.
 * Servers send a preview only when it changes, so a notification without one
 * keeps the previous preview.
 */
export function parseMcpToolCallProgress(
	notification: MCPProgressNotification,
	previous?: MCPToolCallProgress | null
): MCPToolCallProgress {
	return {
		message: notification.message,
		previewUrl: parseMcpProgressPreview(notification._meta) ?? previous?.previewUrl,
		progress: notification.progress,
		total: notification.total
	};
}

/** Video MIME type of a URL by its file extension, or undefined for a non-video URL */
export function getMcpToolVideoMimeType(url: URL): string | undefined {
	const extension = url.pathname.match(FILE_EXTENSION_REGEX)?.[0].slice(1).toLowerCase();

	return extension ? MCP_TOOL_VIDEO_EXTENSION_TO_MIME[extension] : undefined;
}

/**
 * Video files a tool result links on the MCP server that returned it, such as
 * sd-server's http://host:port/mcp/images/<id>.webm. Links to other origins are
 * left alone, so a tool result cannot make the UI download from any host.
 */
export function findMcpToolResultVideoUrls(result: string, serverUrl: string): string[] {
	let serverOrigin: string;

	try {
		serverOrigin = new URL(serverUrl).origin;
	} catch {
		return [];
	}

	const urls = new Set<string>();

	for (const candidate of result.match(MCP_TOOL_RESULT_URL_REGEX) ?? []) {
		let url: URL;

		try {
			url = new URL(candidate);
		} catch {
			continue;
		}

		if (url.origin !== serverOrigin || !getMcpToolVideoMimeType(url)) continue;

		urls.add(url.href);

		if (urls.size >= MCP_TOOL_VIDEO_MAX_COUNT) break;
	}

	return [...urls];
}

/** MIME type of a linked file by its extension (application/octet-stream when unknown) */
export function getMcpToolFileMimeType(url: URL): string {
	const extension = url.pathname.match(FILE_EXTENSION_REGEX)?.[0].slice(1).toLowerCase();

	return (
		(extension ? MCP_TOOL_FILE_EXTENSION_TO_MIME[extension] : undefined) ??
		MCP_TOOL_FILE_DEFAULT_MIME
	);
}

/**
 * Files a tool result links under /files/ on the MCP server that returned it,
 * such as productivity-mcp's http://host:port/files/<token>/report.docx. Only
 * the server's own origin qualifies, and videos are left to the video player.
 */
export function findMcpToolResultFileUrls(result: string, serverUrl: string): string[] {
	let serverOrigin: string;

	try {
		serverOrigin = new URL(serverUrl).origin;
	} catch {
		return [];
	}

	const urls = new Set<string>();

	for (const candidate of result.match(MCP_TOOL_RESULT_URL_REGEX) ?? []) {
		let url: URL;

		try {
			url = new URL(candidate);
		} catch {
			continue;
		}

		if (url.origin !== serverOrigin || !url.pathname.startsWith(MCP_TOOL_FILE_PATH_PREFIX))
			continue;

		if (getMcpToolVideoMimeType(url)) continue;

		urls.add(url.href);

		if (urls.size >= MCP_TOOL_FILE_MAX_COUNT) break;
	}

	return [...urls];
}
