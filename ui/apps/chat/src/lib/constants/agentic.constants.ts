import { MimeTypeAudio, MimeTypeImage, MimeTypeVideo } from '#lib/enums/index.ts';
import type { AgenticConfig } from '#lib/types/agentic.js';

export const ATTACHMENT_SAVED_REGEX = /\[Attachment saved: ([^\]]+)\]/;

// JSON detection: an attachment placeholder also starts with `[`, but is
// plain text (`[Attachment saved: ...]`), not an array literal. Require the
// first array value (or the closing bracket for an empty array) to look like
// a valid JSON token before attempting JSON.parse.
export const TOOL_RESULT_JSON_OPEN_REGEX = /^(?:\{|\[\s*(?:[[\]"{\-0-9]|true|false|null))/;

// Search-summary wire format used by file-glob and grep tools:
//   <matches>
//   ---
//   Total matches: N
export const SEARCH_SUMMARY = {
	SEPARATOR: '---\n',
	TOTAL_REGEX: /Total matches:\s*(\d+)/
} as const;

// Separator rendered between stats in the tool-result footer (e.g. between a
// result message and the byte/edit count). Plain ASCII spaces bracket a hyphen
// so the whole " - " sits on one visual line even when the surrounding text
// wraps mid-paragraph.
export const RESULT_STAT_SEPARATOR = ' - ';

// Separator between the assistant text sections of a grouped agentic
// session when they are joined for the clipboard.
export const AGENTIC_TEXT_COPY_SEPARATOR = '\n\n';

export const DEFAULT_AGENTIC_CONFIG: AgenticConfig = {
	enabled: true,
	maxTurns: 100
} as const;

export const REASONING_TAGS = {
	END: '</think>',
	START: '<think>'
} as const;

/**
 * @deprecated Legacy reasoning tags - only used for migration of old stored messages.
 * New messages use the dedicated reasoningContent field.
 */
export const LEGACY_REASONING_TAGS = {
	END: '<<<reasoning_content_end>>>',
	START: '<<<reasoning_content_start>>>'
} as const;

/**
 * @deprecated Legacy regex patterns - only used for migration of old stored messages.
 */
export const LEGACY_AGENTIC_REGEX = {
	AGENTIC_TOOL_CALL_BLOCK: /\n*<<<AGENTIC_TOOL_CALL_START>>>[\s\S]*?<<<AGENTIC_TOOL_CALL_END>>>/g,
	AGENTIC_TOOL_CALL_OPEN: /\n*<<<AGENTIC_TOOL_CALL_START>>>[\s\S]*$/,
	COMPLETED_TOOL_CALL:
		/<<<AGENTIC_TOOL_CALL_START>>>\n<<<TOOL_NAME:(.+?)>>>\n<<<TOOL_ARGS_START>>>([\s\S]*?)<<<TOOL_ARGS_END>>>([\s\S]*?)<<<AGENTIC_TOOL_CALL_END>>>/g,
	HAS_LEGACY_MARKERS: /<<<(?:AGENTIC_TOOL_CALL_START|reasoning_content_start)>>>/,
	REASONING_BLOCK: /<<<reasoning_content_start>>>[\s\S]*?<<<reasoning_content_end>>>/g,
	REASONING_EXTRACT: /<<<reasoning_content_start>>>([\s\S]*?)<<<reasoning_content_end>>>/,
	REASONING_OPEN: /<<<reasoning_content_start>>>[\s\S]*$/
} as const;

// Regex for matching base64-encoded data URIs
export const DATA_URI_BASE64_REGEX = /^data:([^;]+);base64,([A-Za-z0-9+/]+=*)$/;

// Line breaks some servers put inside base64 payloads
export const BASE64_WHITESPACE_REGEX = /\s+/g;

// Handle the model puts in a tool argument to send a chat image: attachment://<refId>
export const ATTACHMENT_REF_PREFIX = 'attachment://';
export const ATTACHMENT_REF_REGEX = /^attachment:\/\/([0-9a-z-]+)$/;

// Words in a tool parameter's name or title that mark it as taking an image; not the
// description, a prompt parameter's description talks about the image too. Video tools
// take their images as first_frame / last_frame; a bare "frame" is often a frame number.
export const IMAGE_PARAM_HINT_REGEX =
	/image|photo|picture|(?:first|last|start|end|init|key)[\s_-]?frame/i;

// Added to such parameters, since tool docs often say to upload the image or pass a
// server path and models then invent one. Must not say base64 or data URI, those words
// pick the encoding the handle is sent as.
export const ATTACHMENT_REF_PARAM_HINT =
	'An image from this chat can be passed here as its attachment://<id> handle (shown next to the image); the client then sends the image itself.';

// Words in a tool parameter's name, title or description that pick the image encoding
export const DATA_URI_HINT_REGEX = /data[\s_-]?ur[il]/i;
export const BASE64_HINT_REGEX = /base64/i;

// Prefix for the filenames of the images and audio a tool result returns
export const MCP_ATTACHMENT_NAME_PREFIX = 'mcp-attachment';

// Default file extension for unknown image types
export const DEFAULT_IMAGE_EXTENSION = 'img';

// Default file extension for unknown audio types
export const DEFAULT_AUDIO_EXTENSION = 'mp3';

// Default file extension for unknown video types
export const DEFAULT_VIDEO_EXTENSION = 'webm';

/**
 * Mapping from image MIME types to file extensions.
 * Used for generating attachment filenames from MIME types.
 */
export const IMAGE_MIME_TO_EXTENSION: Record<string, string> = {
	[MimeTypeImage.GIF]: 'gif',
	[MimeTypeImage.JPEG]: 'jpg',
	[MimeTypeImage.JPG]: 'jpg',
	[MimeTypeImage.PNG]: 'png',
	[MimeTypeImage.WEBP]: 'webp'
} as const;

/**
 * Mapping from audio MIME types to file extensions.
 * Used for generating attachment filenames from MIME types.
 */
export const AUDIO_MIME_TO_EXTENSION: Record<string, string> = {
	[MimeTypeAudio.MP3]: 'mp3',
	[MimeTypeAudio.MP3_MPEG]: 'mp3',
	[MimeTypeAudio.VND_WAVE]: 'wav',
	[MimeTypeAudio.WAV]: 'wav',
	[MimeTypeAudio.WAVE]: 'wav',
	[MimeTypeAudio.X_PN_WAV]: 'wav',
	[MimeTypeAudio.X_WAV]: 'wav',
	[MimeTypeAudio.X_WAVE]: 'wav'
} as const;

/**
 * Mapping from video MIME types to file extensions.
 * Used for generating attachment filenames from MIME types.
 */
export const VIDEO_MIME_TO_EXTENSION: Record<string, string> = {
	[MimeTypeVideo.MP4]: 'mp4',
	[MimeTypeVideo.OGG]: 'ogv',
	[MimeTypeVideo.WEBM]: 'webm'
} as const;
