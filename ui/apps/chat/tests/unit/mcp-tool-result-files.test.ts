import { type MCPServerConfig, MCPTransportType } from '@ggml-org/llama-mcp';
import { CORS_PROXY, CORS_PROXY_ENDPOINT } from '#lib/constants/index.ts';
import { AttachmentType } from '#lib/enums/index.ts';
import { MCP_TOOL_FILE_MAX_COUNT } from '#lib/extensions/mcp/constants/index.ts';
import { fetchToolFile } from '#lib/extensions/mcp/tool-files.ts';
import { findMcpToolResultFileUrls, getMcpToolFileMimeType } from '#lib/extensions/mcp/utils.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const SERVER_URL = 'http://192.168.1.20:8933/mcp';
const DOCX_URL = 'http://192.168.1.20:8933/files/AbC_-123/Q3%20report.docx';
// the result productivity-mcp returns for a written file
const RESULT = JSON.stringify(
	{
		download_url: DOCX_URL,
		link: `[Q3 report.docx](${DOCX_URL})`,
		path: 'C:/ws/Q3 report.docx',
		size_bytes: 3
	},
	null,
	2
);
const config = (overrides: Partial<MCPServerConfig> = {}): MCPServerConfig => ({
	transport: MCPTransportType.STREAMABLE_HTTP,
	url: SERVER_URL,
	...overrides
});

// node has no FileReader
class NodeFileReader {
	error: Error | null = null;
	onerror: (() => void) | null = null;
	onload: (() => void) | null = null;
	result: string | null = null;

	readAsDataURL(blob: Blob) {
		blob.arrayBuffer().then((buffer) => {
			this.result = `data:${blob.type};base64,${Buffer.from(buffer).toString('base64')}`;
			this.onload?.();
		});
	}
}

describe('findMcpToolResultFileUrls', () => {
	it('finds the download url once, even when the link repeats it', () => {
		expect(findMcpToolResultFileUrls(RESULT, SERVER_URL)).toEqual([DOCX_URL]);
	});

	it('ignores other origins, other paths and videos', () => {
		const result = [
			'http://example.com/files/t/a.docx',
			'http://192.168.1.20:9090/files/t/a.docx',
			'https://192.168.1.20:8933/files/t/a.docx',
			'http://192.168.1.20:8933/mcp/images/img-1.png',
			'http://192.168.1.20:8933/files/t/clip.webm'
		].join('\n');

		expect(findMcpToolResultFileUrls(result, SERVER_URL)).toEqual([]);
	});

	it('keeps at most the first few files', () => {
		const result = Array.from(
			{ length: MCP_TOOL_FILE_MAX_COUNT + 2 },
			(_, i) => `http://192.168.1.20:8933/files/t${i}/a.pdf`
		).join(' ');

		expect(findMcpToolResultFileUrls(result, SERVER_URL)).toHaveLength(MCP_TOOL_FILE_MAX_COUNT);
	});

	it('returns nothing for a server url it cannot parse', () => {
		expect(findMcpToolResultFileUrls(RESULT, 'not a url')).toEqual([]);
	});
});

describe('getMcpToolFileMimeType', () => {
	it('maps document extensions and falls back to a generic binary type', () => {
		expect(getMcpToolFileMimeType(new URL('http://h/a.pdf'))).toBe('application/pdf');
		expect(getMcpToolFileMimeType(new URL('http://h/a.XLSX?x=1'))).toContain('spreadsheetml');
		expect(getMcpToolFileMimeType(new URL('http://h/a.bin'))).toBe('application/octet-stream');
		expect(getMcpToolFileMimeType(new URL('http://h/noext'))).toBe('application/octet-stream');
	});
});

describe('fetchToolFile', () => {
	beforeEach(() => {
		vi.stubGlobal('FileReader', NodeFileReader);
	});

	afterEach(() => {
		vi.restoreAllMocks();
		vi.unstubAllGlobals();
	});

	it('keeps the file as a downloadable attachment with its decoded name', async () => {
		const fetchMock = vi.fn().mockResolvedValue(
			new Response(new Uint8Array([1, 2, 3]), {
				headers: { 'content-type': 'application/octet-stream' }
			})
		);

		vi.stubGlobal('fetch', fetchMock);

		const file = await fetchToolFile(config({ headers: { 'x-api-key': 's' } }), DOCX_URL);

		expect(String(fetchMock.mock.calls[0][0])).toBe(DOCX_URL);
		expect(fetchMock.mock.calls[0][1].headers).toEqual({ 'x-api-key': 's' });
		expect(file).toMatchObject({
			base64Data: 'AQID',
			name: 'Q3 report.docx',
			size: 3,
			type: AttachmentType.FILE
		});
		// a generic Content-Type loses to the extension
		expect(file.mimeType).toContain('wordprocessingml');
	});

	it('goes through the CORS proxy when the server does', async () => {
		const fetchMock = vi.fn().mockResolvedValue(new Response(new Uint8Array([1])));

		vi.stubGlobal('fetch', fetchMock);
		vi.stubGlobal('window', { location: { origin: 'http://localhost:8080' } });

		await fetchToolFile(config({ useProxy: true }), DOCX_URL);

		const requested = new URL(String(fetchMock.mock.calls[0][0]));

		expect(requested.pathname).toContain(CORS_PROXY_ENDPOINT);
		expect(requested.searchParams.get(CORS_PROXY.URL_PARAM)).toBe(DOCX_URL);
	});

	it('fails on an HTTP error', async () => {
		vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('gone', { status: 404 })));

		await expect(fetchToolFile(config(), DOCX_URL)).rejects.toThrow('HTTP 404');
	});
});
