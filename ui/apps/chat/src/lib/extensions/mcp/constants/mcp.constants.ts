import { MCPTransportType } from '@ggml-org/llama-mcp';
import Globe from '@lucide/svelte/icons/globe';
import Radio from '@lucide/svelte/icons/radio';
import Zap from '@lucide/svelte/icons/zap';
import { MimeTypeImage, MimeTypeVideo } from '#lib/enums/index.ts';
import type { Component } from 'svelte';

/** The name the app registers under for an MCP sign-in, shown on the authorization page. */
export const MCP_OAUTH_CLIENT_NAME = 'Llama Chat';

/** Maximum number of MCP server avatars to display in the chat form */
export const MAX_DISPLAYED_MCP_AVATARS = 4;

/** Human-readable labels for MCP transport types */
export const MCP_TRANSPORT_LABELS: Record<MCPTransportType, string> = {
	[MCPTransportType.SSE]: 'SSE',
	[MCPTransportType.STREAMABLE_HTTP]: 'HTTP',
	[MCPTransportType.WEBSOCKET]: 'WebSocket'
};

/** Icon components for MCP transport types */
export const MCP_TRANSPORT_ICONS: Record<MCPTransportType, Component> = {
	[MCPTransportType.SSE]: Radio,
	[MCPTransportType.STREAMABLE_HTTP]: Globe,
	[MCPTransportType.WEBSOCKET]: Zap
};

/**
 * The surface an MCP server's card sits on: a card of its own in Settings, and on a phone, where
 * the cards sit straight in a sheet, the inset group surface every other sheet group has.
 */
export const MCP_SERVER_CARD_SURFACE_CLASS = 'max-md:inset-group-surface';

/**
 * Progress notification `_meta` key under which the stable-diffusion.cpp server
 * sends its job state and a live preview of the image being made.
 */
export const MCP_PROGRESS_META_KEY = 'sdcpp/progress';

/** Largest progress preview the UI shows, in base64 characters */
export const MCP_PROGRESS_PREVIEW_MAX_BASE64_CHARS = 1_000_000;

/** Raster image types a progress preview may use */
export const MCP_PROGRESS_PREVIEW_MIME_TYPES = new Set<string>([
	MimeTypeImage.PNG,
	MimeTypeImage.JPEG,
	MimeTypeImage.WEBP
]);

/** Video files a tool result can link (by file extension) for the UI to download and play */
export const MCP_TOOL_VIDEO_EXTENSION_TO_MIME: Record<string, string> = {
	m4v: MimeTypeVideo.MP4,
	mp4: MimeTypeVideo.MP4,
	ogv: MimeTypeVideo.OGG,
	webm: MimeTypeVideo.WEBM
};

/** Most linked videos the UI downloads from one tool result */
export const MCP_TOOL_VIDEO_MAX_COUNT = 4;

/** Largest linked video the UI downloads, in bytes */
export const MCP_TOOL_VIDEO_MAX_BYTES = 64 * 1024 * 1024;

/**
 * Path prefix under which an MCP server serves the files its tools wrote (the
 * productivity server's /files/<token>/<name>). A tool result may link any file there.
 */
export const MCP_TOOL_FILE_PATH_PREFIX = '/files/';

/** File types a linked file is named by, when the server does not send a usable Content-Type */
export const MCP_TOOL_FILE_EXTENSION_TO_MIME: Record<string, string> = {
	csv: 'text/csv',
	docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
	drawio: 'application/vnd.jgraph.mxfile',
	json: 'application/json',
	md: 'text/markdown',
	pdf: 'application/pdf',
	pptx: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
	svg: 'image/svg+xml',
	txt: 'text/plain',
	xlsx: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
	zip: 'application/zip'
};

/** MIME type of a linked file nothing else identifies */
export const MCP_TOOL_FILE_DEFAULT_MIME = 'application/octet-stream';

/** Most linked files the UI downloads from one tool result */
export const MCP_TOOL_FILE_MAX_COUNT = 4;

/** Largest linked file the UI downloads, in bytes */
export const MCP_TOOL_FILE_MAX_BYTES = 64 * 1024 * 1024;

/** http(s) URLs in tool result text: ends at whitespace, quotes or brackets, never on punctuation */
export const MCP_TOOL_RESULT_URL_REGEX =
	/https?:\/\/[^\s"'`<>()[\]{}\\]*[^\s"'`<>()[\]{}\\.,;:!?]/gi;
