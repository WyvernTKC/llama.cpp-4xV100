/**
 * Minimum fields needed to display or identify an MCP server.
 */
export interface MCPServerDisplayInfo {
	id: string;
	name?: string;
	/** User-defined display name, takes precedence over every automatic label. */
	displayName?: string;
	url: string;
}

export type MCPServerSettingsEntry = MCPServerDisplayInfo & {
	enabled: boolean;
	headers?: string;
	iconUrl?: string;
	useProxy?: boolean;
};

/** Params of a progress notification as an MCP server sends them to a running tool call */
export type MCPProgressNotification = {
	progress: number;
	total?: number;
	message?: string;
	_meta?: Record<string, unknown>;
};

/** What a running MCP tool call last reported in its progress notifications */
export interface MCPToolCallProgress {
	progress: number;
	total?: number;
	message?: string;
	/** Data URL of the latest preview image, kept until a newer one arrives */
	previewUrl?: string;
}
