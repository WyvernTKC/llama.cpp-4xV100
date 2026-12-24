// The decide tool: what its items name in the chat, the request it sends to
// /v1/decision and the result the model reads.

import { AGENT_TOOLS } from '#lib/constants/index.ts';
import {
	AttachmentType,
	BuiltInTool,
	DecideQuestionType,
	MessageRole,
	MessageType
} from '#lib/enums/index.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { DecisionService } from '#lib/services/decision.service.ts';
import type {
	ApiDecisionRequest,
	DatabaseMessage,
	DatabaseMessageExtra
} from '#lib/types/index.ts';
import type { DecideQuestion } from '#lib/utils/index.ts';
import {
	decideRequestQuestions,
	expandDecideItems,
	parseDecideResult,
	readDecideAnswer,
	resolveDecideHandle
} from '#lib/utils/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/services/database.service.ts', () => ({
	DatabaseService: { getConversation: vi.fn(), getConversationMessages: vi.fn() }
}));

// no canvas in node: the images go out as they are
vi.mock('#lib/utils/cap-img-size.ts', () => ({
	capImageDataUrlSize: vi.fn(async (url: string) => url)
}));

const IMAGE = 'data:image/png;base64,AAAA';
const CALL_ID = 'call-now';

let clock = 0;

function message(
	role: MessageRole,
	content: string,
	more: Partial<DatabaseMessage> = {}
): DatabaseMessage {
	clock++;

	return {
		children: [],
		content,
		convId: 'conv',
		id: `m${clock}`,
		parent: clock > 1 ? `m${clock - 1}` : null,
		role,
		timestamp: clock,
		type: MessageType.TEXT,
		...more
	} as DatabaseMessage;
}

function calls(...list: [id: string, name: string][]): string {
	return JSON.stringify(
		list.map(([id, name]) => ({ function: { arguments: '{}', name }, id, type: 'function' }))
	);
}

const textFile = (name: string, content: string): DatabaseMessageExtra => ({
	content,
	name,
	type: AttachmentType.TEXT
});

/** A chat with a file, an image, a tool result, an earlier decide call and the call now running. */
function chat(): DatabaseMessage[] {
	clock = 0;

	return [
		message(MessageRole.USER, 'First question', {
			extra: [
				textFile('list.txt', '- one\n- two\n\n3. three'),
				{ base64Url: IMAGE, name: 'cat.png', refId: 'img-1', type: AttachmentType.IMAGE }
			]
		}),
		message(MessageRole.ASSISTANT, 'First answer'),
		message(MessageRole.USER, 'cwd changed', { isSynthetic: true }),
		message(MessageRole.USER, 'Second question'),
		message(MessageRole.ASSISTANT, '', {
			toolCalls: calls(['t1', BuiltInTool.SERVER_READ_FILE], ['t2', BuiltInTool.BROWSER_DECIDE])
		}),
		message(MessageRole.TOOL, 'file text', { toolCallId: 't1' }),
		message(MessageRole.TOOL, '{"results":[]}', { toolCallId: 't2' }),
		message(MessageRole.ASSISTANT, 'Let me sort these', {
			toolCalls: calls([CALL_ID, BuiltInTool.BROWSER_DECIDE])
		})
	];
}

describe('resolveDecideHandle', () => {
	const resolve = (handle: string, branch = chat()) =>
		resolveDecideHandle(handle, {
			attachmentRefs: new Map([['img-1', IMAGE]]),
			branch,
			toolCallId: CALL_ID
		});

	it('finds an image by its id or name and a file by its name', () => {
		expect(resolve('attachment://img-1')).toMatchObject({ images: [IMAGE], text: '' });
		expect(resolve('attachment://cat.png')).toMatchObject({ images: [IMAGE], text: '' });
		expect(resolve('attachment://list.txt')).toMatchObject({
			images: [],
			label: 'attachment://list.txt',
			text: '- one\n- two\n\n3. three'
		});
	});

	it('takes the newest of two files with one name', () => {
		const branch = [
			message(MessageRole.USER, '', { extra: [textFile('a.txt', 'old')] }),
			message(MessageRole.USER, '', { extra: [textFile('a.txt', 'new')] })
		];

		expect(resolve('attachment://a.txt', branch).text).toBe('new');
	});

	it('counts messages back from the newest, without the ones the app wrote', () => {
		expect(resolve('chat://user_message').text).toBe('Second question');
		expect(resolve('chat://user_message/2').text).toContain('First question');
	});

	it('names a message by its handle and the start of its text', () => {
		expect(resolve('chat://user_message').label).toBe('chat://user_message Second question');
		expect(resolve('chat://user_message/2').label).toBe('chat://user_message/2 First question');
	});

	it('gives a message whole, with its files and images', () => {
		const source = resolve('chat://user_message/2');

		expect(source.text).toContain('list.txt');
		expect(source.text).toContain('- two');
		expect(source.images).toEqual([IMAGE]);
	});

	it('skips the turn that asks and the results of decide', () => {
		expect(resolve('chat://assistant_message').text).toBe('First answer');
		expect(resolve('chat://tool_result').text).toBe('file text');
	});

	it('says what there is when a handle names nothing', () => {
		expect(() => resolve('attachment://nope.txt')).toThrow('it has list.txt, cat.png');
		expect(() => resolve('chat://tool_result/2')).toThrow('this chat has 1');
		expect(() => resolve('chat://last_message')).toThrow('chat://user_message');
	});

	it('refuses audio and a PDF with more pages than an item can have', () => {
		const pages = Array(AGENT_TOOLS.DECIDE_MAX_IMAGES + 1).fill(IMAGE);
		const branch = [
			message(MessageRole.USER, '', {
				extra: [
					{ base64Data: 'AA', mimeType: 'audio/wav', name: 'a.wav', type: AttachmentType.AUDIO },
					{
						base64Data: '',
						content: '',
						images: pages,
						name: 'scan.pdf',
						processedAsImages: true,
						type: AttachmentType.PDF
					}
				]
			})
		];

		expect(() => resolve('attachment://a.wav', branch)).toThrow('no text and no image');
		expect(() => resolve('attachment://scan.pdf', branch)).toThrow('one by one');
	});
});

describe('expandDecideItems', () => {
	const file = { images: [], label: 'f', text: '- one\n* two\n\n3. three\n4 apples' };

	it('keeps an item whole unless lines are asked for', () => {
		expect(expandDecideItems(['a\nb', 'chat://user_message'], false, () => file)).toEqual([
			{ images: [], label: 'a b', text: 'a\nb' },
			file
		]);
	});

	it('takes every line of a text, without its list mark', () => {
		const lines = expandDecideItems(['attachment://f'], true, () => file);

		expect(lines.map((s) => s.text)).toEqual(['one', 'two', 'three', '4 apples']);
	});
});

describe('questions and answers', () => {
	const choice: DecideQuestion = {
		id: 'c',
		options: ['red', 'green', 'blue'],
		question: 'Which?',
		type: DecideQuestionType.CHOICE
	};
	const score: DecideQuestion = { ...choice, id: 's', type: DecideQuestionType.SCORE };
	const yesNo: DecideQuestion = {
		id: 'y',
		options: ['yes', 'no'],
		question: 'So?',
		type: DecideQuestionType.YES_NO
	};

	it('writes the questions as the endpoint takes them', () => {
		expect(decideRequestQuestions([choice, score, yesNo])).toEqual({
			c: {
				criteria: { blue: null, green: null, red: null },
				instructions: 'Which?',
				type: 'choice'
			},
			s: { criteria: ['red', 'green', 'blue'], instructions: 'Which?', type: 'score' },
			y: { instructions: 'So?', type: 'noul' }
		});
	});

	it('reads each type, rounded, without the improbable options', () => {
		expect(
			readDecideAnswer(choice, {
				choice: 'green',
				coverage: 0.99,
				probabilities: { blue: 0.0004, green: 0.98765, red: 0.0119 },
				type: 'choice'
			})
		).toEqual({ answer: 'green', probabilities: { green: 0.988, red: 0.012 } });
		expect(
			readDecideAnswer(score, {
				probabilities: { '0': 0.1, '1': 0.3, '2': 0.6 },
				score: 1.5,
				type: 'score'
			})
		).toEqual({ answer: 'blue', probabilities: { blue: 0.6, green: 0.3, red: 0.1 }, score: 1.5 });
		expect(readDecideAnswer(yesNo, { noul: 0.25, type: 'noul' })).toEqual({
			answer: 'no',
			probabilities: { no: 0.75, yes: 0.25 }
		});
	});

	it('gives the coverage only when it is low', () => {
		expect(readDecideAnswer(yesNo, { coverage: 0.2, noul: 1, type: 'noul' })?.coverage).toBe(0.2);
		expect(readDecideAnswer(yesNo, { coverage: 0.5, noul: 1, type: 'noul' })).not.toHaveProperty(
			'coverage'
		);
	});

	it('reads back only a decide result', () => {
		expect(parseDecideResult('{"results":[],"total_items":0}')).not.toBeNull();
		expect(parseDecideResult('Error: x')).toBeNull();
		expect(parseDecideResult('null')).toBeNull();
		expect(parseDecideResult('{"results":1}')).toBeNull();
	});
});

describe('DecisionService.executeTool', () => {
	const questions = [{ id: 'ok', question: 'Is it fine?', type: 'yes_no' }];
	const requests: ApiDecisionRequest[] = [];

	/** The server's reply to the n-th request, from 0. */
	let reply: (index: number, signal?: AbortSignal | null) => Response | Promise<Response>;

	const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
	const failed = (status: number, text: string) => json({ error: { message: text } }, status);
	const answered = () => json({ answers: { ok: { coverage: 1, noul: 0.9, type: 'noul' } } });
	const run = (args: Record<string, unknown>, signal?: AbortSignal) =>
		DecisionService.executeTool(
			{ questions, ...args },
			{
				attachmentRefs: new Map([['img-1', IMAGE]]),
				conversationId: 'conv',
				model: 'the-model',
				toolCallId: CALL_ID
			},
			signal
		);

	beforeEach(() => {
		requests.length = 0;
		reply = answered;
		vi.stubGlobal('window', { location: { href: 'http://localhost/' } });
		vi.stubGlobal(
			'fetch',
			vi.fn(async (url: string, init: RequestInit) => {
				expect(url).toContain('/v1/decision');
				requests.push(JSON.parse(String(init.body)));

				return reply(requests.length - 1, init.signal);
			})
		);

		const messages = chat();

		vi.mocked(DatabaseService.getConversation).mockResolvedValue({
			currNode: messages[messages.length - 1].id
		} as Awaited<ReturnType<typeof DatabaseService.getConversation>>);
		vi.mocked(DatabaseService.getConversationMessages).mockResolvedValue(messages);
	});

	afterEach(() => {
		vi.unstubAllGlobals();
		vi.clearAllMocks();
	});

	it('asks about each item with the model of the chat and returns the answers', async () => {
		const { content, isError } = await run({ items: ['a', 'attachment://img-1'] });

		expect(isError).toBe(false);
		expect(requests).toHaveLength(2);
		expect(requests[0]).toMatchObject({ model: 'the-model', state: 'a' });
		expect(requests[0]).not.toHaveProperty('images');
		expect(requests[1].images).toEqual([IMAGE]);
		expect(requests[1].state).not.toBe('');
		expect(JSON.parse(content)).toEqual({
			results: [
				{ answers: { ok: { answer: 'yes', probabilities: { no: 0.1, yes: 0.9 } } }, item: 'a' },
				{
					answers: { ok: { answer: 'yes', probabilities: { no: 0.1, yes: 0.9 } } },
					item: 'attachment://img-1'
				}
			],
			total_items: 2
		});
	});

	it('reads the chat only for a handle', async () => {
		await run({ items: ['a'] });
		expect(DatabaseService.getConversationMessages).not.toHaveBeenCalled();

		await run({ items: ['attachment://list.txt'], split_lines: true });
		expect(requests.slice(1).map((r) => r.state)).toEqual(['one', 'two', 'three']);
	});

	it('stops at the cap and goes on from the offset', async () => {
		const items = Array.from({ length: AGENT_TOOLS.DECIDE_MAX_ITEMS + 2 }, (_, i) => `i${i}`);
		const first = JSON.parse((await run({ items })).content);

		expect(first.results).toHaveLength(AGENT_TOOLS.DECIDE_MAX_ITEMS);
		expect(first.next_offset).toBe(AGENT_TOOLS.DECIDE_MAX_ITEMS);

		const rest = JSON.parse((await run({ items, offset: first.next_offset })).content);

		expect(rest.results.map((r: { item: string }) => r.item)).toEqual(items.slice(-2));
		expect(rest).not.toHaveProperty('next_offset');
		expect((await run({ items: ['a'], offset: 5 })).isError).toBe(true);
	});

	it.each([
		[404, 'File Not Found', 'no /decision endpoint'],
		[501, 'This server does not support image input for decisions.', 'image input'],
		[400, 'questions.ok: "criteria" must be an object', '"criteria" must be an object']
	])('turns a %i into a readable tool error', async (status, text, expected) => {
		reply = () => failed(status, text);

		const { content, isError } = await run({ items: ['a', 'b'] });

		expect(isError).toBe(true);
		expect(content.startsWith('Error: ')).toBe(true);
		expect(content).toContain(expected);
		// only a refused request can be about one item alone
		expect(requests).toHaveLength(status === 400 ? 2 : 1);
	});

	it('keeps the other answers when one item is refused', async () => {
		reply = (i) => (i === 1 ? failed(400, 'too long') : answered());

		const { results } = JSON.parse((await run({ items: ['a', 'b', 'c'] })).content);

		expect(results[1]).toEqual({ error: expect.stringContaining('too long'), item: 'b' });
		expect(results[2].answers.ok.answer).toBe('yes');
	});

	it('keeps the answers so far when the server fails midway', async () => {
		reply = (i) => (i === 1 ? failed(500, 'broken') : answered());

		const result = JSON.parse((await run({ items: ['a', 'b', 'c'] })).content);

		expect(result.results).toHaveLength(1);
		expect(result.next_offset).toBe(1);
		expect(result.note).toContain('broken');
	});

	it('names an unknown handle without asking the server', async () => {
		const { content, isError } = await run({ items: ['attachment://nope.txt'] });

		expect(isError).toBe(true);
		expect(content).toContain('list.txt');
		expect(requests).toHaveLength(0);
	});

	it('throws an abort when the user stops, and asks nothing more', async () => {
		const controller = new AbortController();

		reply = (i, signal) =>
			i === 0
				? answered()
				: new Promise((_, reject) => {
						signal?.addEventListener('abort', () =>
							reject(new DOMException('Aborted', 'AbortError'))
						);
						controller.abort();
					});

		await expect(run({ items: ['a', 'b', 'c'] }, controller.signal)).rejects.toMatchObject({
			name: 'AbortError'
		});
		expect(requests).toHaveLength(2);
	});
});
