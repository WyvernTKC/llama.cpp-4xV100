// Guards that the pre-encode renders the prompt the next turn renders: the template options the
// turn sends (reasoning effort, enable_thinking, the custom chat_template_kwargs) go along, so the
// server warms that very prefix. Inkling writes the effort ahead of the first user message: an
// effort the pre-encode left out re-prefilled the whole chat, and the turn after it again.

import { MessageRole } from '#lib/enums/index.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import type { ApiChatMessageData } from '#lib/types/index.ts';
import { afterEach, describe, expect, it, vi } from 'vitest';

const messages: ApiChatMessageData[] = [
	{ content: 'Hello', role: MessageRole.USER },
	{ content: 'Hi there', role: MessageRole.ASSISTANT }
];

function stubFetch() {
	const fetchMock = vi
		.fn()
		.mockResolvedValue(
			new Response(JSON.stringify({ timings: { cache_n: 0, prompt_n: 7 } }), { status: 200 })
		);

	vi.stubGlobal('fetch', fetchMock);

	return () => JSON.parse(fetchMock.mock.calls[0][1].body as string) as Record<string, unknown>;
}

afterEach(() => {
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
});

describe('pre-encode template options', () => {
	it('sends the reasoning effort and enable_thinking of the turn', async () => {
		const body = stubFetch();

		await ChatService.preEncode(messages, null, false, undefined, undefined, {
			enableThinking: true,
			reasoningEffort: 'max'
		});

		expect(body().reasoning_effort).toBe('max');
		expect(body().chat_template_kwargs).toEqual({ enable_thinking: true });
		expect(body().n_predict).toBe(0);
	});

	it('leaves them out when the turn leaves them to the server', async () => {
		const body = stubFetch();

		await ChatService.preEncode(messages, null, false, undefined, undefined, {});

		expect(body()).not.toHaveProperty('reasoning_effort');
		expect(body()).not.toHaveProperty('chat_template_kwargs');
	});

	it('takes only the prompt-shaping keys of the custom params, last as the turn does', async () => {
		const body = stubFetch();

		await ChatService.preEncode(messages, null, false, undefined, undefined, {
			custom: JSON.stringify({
				chat_template_kwargs: { reasoning_effort: 'low' },
				n_predict: 512,
				stream: true,
				temperature: 0.2
			}),
			enableThinking: true
		});

		expect(body().chat_template_kwargs).toEqual({ reasoning_effort: 'low' });
		expect(body().n_predict).toBe(0);
		expect(body().stream).toBe(false);
		expect(body()).not.toHaveProperty('temperature');
	});

	it('ignores custom params that do not parse', async () => {
		const body = stubFetch();

		vi.spyOn(console, 'warn').mockImplementation(() => {});

		await ChatService.preEncode(messages, null, false, undefined, undefined, {
			custom: '{not json',
			reasoningEffort: 'high'
		});

		expect(body().reasoning_effort).toBe('high');
	});
});
