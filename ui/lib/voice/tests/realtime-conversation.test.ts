// Guards the realtime conversation client against llama-server's /v1/realtime protocol
// (tools/server/README.md): the session it asks for, turns in both kinds of session, a
// cancelled response's late events, tool calls and their results, and every way a session ends.

import { RealtimeError, RealtimeUnsupportedError } from '../src/errors.js';
import { base64ToBytes, pcm16ToBase64 } from '../src/pcm.js';
import { RealtimeConversation } from '../src/realtime-conversation.js';
import {
	type RealtimeConversationOptions,
	type VoiceServerContext,
	type VoiceToolCall
} from '../src/types.js';
import { FakeWebSocket } from './fakes/web-socket.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const context: VoiceServerContext = {
	resolveUrl: (path) => new URL(path, 'http://localhost:8080/').toString()
};
const session = (turnDetection: object | null, type = 'session.updated') => ({
	session: {
		audio: {
			input: { format: { rate: 16_000 }, turn_detection: turnDetection },
			output: { format: { rate: 24_000 } }
		},
		type: 'realtime'
	},
	type
});
const TWO_WAY = { type: 'semantic_vad' };

async function open(
	options: Partial<RealtimeConversationOptions> = {},
	turnDetection: object | null = null
) {
	const conversation = new RealtimeConversation(context, { sampleRate: 16_000, ...options });
	const connected = conversation.connect();
	const socket = FakeWebSocket.last;

	socket.emit(session(turnDetection, 'session.created'));
	socket.emit(session(turnDetection));

	return { conversation, session: await connected, socket };
}

beforeEach(() => {
	vi.stubGlobal('WebSocket', FakeWebSocket);
});

afterEach(() => {
	FakeWebSocket.instances = [];
	vi.unstubAllGlobals();
	vi.useRealTimers();
});

describe('RealtimeConversation', () => {
	it('asks for speech with its text, in the chosen voice, at the rate of the microphone', async () => {
		const { session, socket } = await open({ model: 'org/model', voice: 'female' }, TWO_WAY);

		expect(socket.url).toBe('ws://localhost:8080/v1/realtime?model=org%2Fmodel');
		expect(socket.sent).toEqual([
			{
				session: {
					audio: {
						input: { format: { rate: 16_000, type: 'audio/pcm' } },
						output: { voice: 'female' }
					},
					output_modalities: ['text', 'audio'],
					type: 'realtime'
				},
				type: 'session.update'
			}
		]);
		expect(session).toEqual({ outputRate: 24_000, twoWay: true });
	});

	it('leaves the voice to the model when none is chosen', async () => {
		const { session, socket } = await open();

		expect(socket.sent[0]).not.toHaveProperty('session.audio.output');
		expect(session.twoWay).toBe(false);
	});

	it('hands over the system prompt and the tools', async () => {
		const tools = [{ name: 'get_time', parameters: {}, type: 'function' as const }];
		const { socket } = await open({ instructions: 'Be brief.', tools });

		expect(socket.sent[0].session).toMatchObject({ instructions: 'Be brief.', tools });
	});

	it('streams audio only while the session is open', async () => {
		const conversation = new RealtimeConversation(context, { sampleRate: 16_000 });
		const connected = conversation.connect();

		conversation.append(Int16Array.from([1]));
		FakeWebSocket.last.emit(session(null, 'session.created'));
		FakeWebSocket.last.emit(session(null));
		await connected;
		conversation.append(Int16Array.from([1, 2]));

		expect(FakeWebSocket.last.sentTypes).toEqual(['session.update', 'input_audio_buffer.append']);
		expect(Array.from(base64ToBytes(FakeWebSocket.last.sent[1].audio as string))).toEqual([
			1, 0, 2, 0
		]);
	});

	it('hands on the text and audio of a response', async () => {
		const events: unknown[] = [];
		const { conversation, socket } = await open({
			onAudio: (samples) => events.push(Array.from(samples)),
			onResponseEnd: () => events.push('end'),
			onResponseStart: () => events.push('start'),
			onText: (delta) => events.push(delta)
		});

		conversation.append(Int16Array.from([1]));
		conversation.endTurn();
		expect(conversation.busy).toBe(true);
		expect(socket.sentTypes.slice(-2)).toEqual(['input_audio_buffer.commit', 'response.create']);

		socket.emit({ type: 'response.created' });
		socket.emit({ delta: 'Hi', type: 'response.output_text.delta' });
		socket.emit({
			delta: pcm16ToBase64(Int16Array.from([5, -6])),
			type: 'response.output_audio.delta'
		});
		expect(conversation.busy).toBe(true);
		socket.emit({ type: 'response.done' });

		expect(conversation.busy).toBe(false);
		expect(events).toEqual(['start', 'Hi', [5, -6], 'end']);
	});

	describe('tool calls', () => {
		const RESULT = 'conversation.item.create';
		const callItem = (id: string, status = 'completed') => ({
			item: {
				arguments: '{"city":"Paris"}',
				call_id: id,
				name: 'weather',
				status,
				type: 'function_call'
			},
			type: 'response.output_item.done'
		});
		const results = (socket: FakeWebSocket) =>
			socket.sent
				.filter(({ type }) => type === RESULT)
				.map(({ item }) => item as { call_id: string; output: string; type: string });

		/** Tools that end when the test says so. */
		function heldTools() {
			const held = new Map<string, { reject: (e: Error) => void; resolve: (r: string) => void }>();
			const signals: AbortSignal[] = [];
			const onToolCall = vi.fn(({ id }: VoiceToolCall, signal: AbortSignal) => {
				signals.push(signal);

				return new Promise<string>((resolve, reject) => held.set(id, { reject, resolve }));
			});

			return { held, onToolCall, signals };
		}

		it('sends the results as they come in while a two-way model goes on', async () => {
			const { held, onToolCall } = heldTools();
			const { conversation, socket } = await open({ onToolCall }, TWO_WAY);

			socket.emit({ type: 'response.created' });
			socket.emit(callItem('a'));
			socket.emit(callItem('b'));
			socket.emit({ type: 'response.done' });
			expect(onToolCall.mock.calls[0][0]).toEqual({
				arguments: '{"city":"Paris"}',
				id: 'a',
				name: 'weather'
			});
			expect(conversation.busy).toBe(false);

			held.get('b')!.resolve('rain');
			await vi.waitFor(() => expect(results(socket)).toHaveLength(1));
			held.get('a')!.reject(new Error('no network'));
			await vi.waitFor(() => expect(results(socket)).toHaveLength(2));

			expect(results(socket)).toEqual([
				{ call_id: 'b', output: 'rain', type: 'function_call_output' },
				{ call_id: 'a', output: 'Error: no network', type: 'function_call_output' }
			]);
			expect(socket.sentTypes).not.toContain('response.create');
		});

		it('in turns, asks for the answer once the last result is in', async () => {
			const { held, onToolCall } = heldTools();
			const { conversation, socket } = await open({ onToolCall });

			socket.emit({ type: 'response.created' });
			socket.emit(callItem('a'));
			socket.emit(callItem('b'));
			held.get('a')!.resolve('1');
			await vi.waitFor(() => expect(results(socket)).toHaveLength(1));
			socket.emit({ type: 'response.done' });
			expect(conversation.busy).toBe(true);
			expect(socket.sentTypes).not.toContain('response.create');

			held.get('b')!.resolve('2');
			await vi.waitFor(() => expect(socket.sentTypes.at(-1)).toBe('response.create'));
			expect(conversation.busy).toBe(true);
			socket.emit({ type: 'response.created' });
			socket.emit({ type: 'response.done' });
			expect(conversation.busy).toBe(false);
			expect(socket.sentTypes.filter((type) => type === 'response.create')).toHaveLength(1);
		});

		it('in turns, cancel() stops the tools and tells the model', async () => {
			const { held, onToolCall, signals } = heldTools();
			const { conversation, socket } = await open({ onToolCall });

			socket.emit({ type: 'response.created' });
			socket.emit(callItem('a'));
			socket.emit({ type: 'response.done' });
			conversation.cancel();

			expect(signals[0].aborted).toBe(true);
			expect(conversation.busy).toBe(false);
			held.get('a')!.resolve('late');
			await Promise.resolve();
			expect(results(socket)).toEqual([
				{ call_id: 'a', output: 'The user stopped the call.', type: 'function_call_output' }
			]);
			expect(socket.sentTypes).not.toContain('response.cancel');
			expect(socket.sentTypes).not.toContain('response.create');
		});

		it('runs no call that was cut, and stops the others with the session', async () => {
			const { onToolCall, signals } = heldTools();
			const { conversation, socket } = await open({ onToolCall }, TWO_WAY);

			socket.emit(callItem('a', 'cancelled'));
			expect(onToolCall).not.toHaveBeenCalled();

			socket.emit(callItem('b'));
			conversation.close();
			expect(signals[0].aborted).toBe(true);
		});
	});

	it('does not commit a turn without audio', async () => {
		const { conversation, socket } = await open();

		conversation.endTurn();
		conversation.append(Int16Array.from([1]));
		conversation.endTurn();
		conversation.endTurn();

		expect(socket.sentTypes.filter((type) => type === 'input_audio_buffer.commit')).toHaveLength(1);
	});

	it('drops what still comes of a cancelled response, not the next one', async () => {
		const onText = vi.fn();
		const { conversation, socket } = await open({ onText }, TWO_WAY);

		conversation.cancel();
		expect(socket.sentTypes).not.toContain('response.cancel');

		socket.emit({ type: 'response.created' });
		conversation.cancel();
		conversation.cancel();
		expect(socket.sentTypes.filter((type) => type === 'response.cancel')).toHaveLength(1);

		socket.emit({ delta: 'late', type: 'response.output_text.delta' });
		socket.emit({ type: 'response.done' });
		socket.emit({ type: 'response.created' });
		socket.emit({ delta: 'next', type: 'response.output_text.delta' });

		expect(onText.mock.calls).toEqual([['next']]);
	});

	it('cancels a response that has not started yet', async () => {
		const onText = vi.fn();
		const { conversation, socket } = await open({ onText });

		conversation.append(Int16Array.from([1]));
		conversation.endTurn();
		conversation.cancel();
		conversation.append(Int16Array.from([2]));
		conversation.endTurn();

		socket.emit({ type: 'response.created' });
		socket.emit({ delta: 'first', type: 'response.output_text.delta' });
		socket.emit({ type: 'response.done' });
		expect(conversation.busy).toBe(true);
		socket.emit({ type: 'response.created' });
		socket.emit({ delta: 'second', type: 'response.output_text.delta' });

		expect(onText.mock.calls).toEqual([['second']]);
	});

	it('goes on after a refused response', async () => {
		const onError = vi.fn();
		const onText = vi.fn();
		const { conversation, socket } = await open({ onError, onText });

		conversation.append(Int16Array.from([1]));
		conversation.endTurn();
		conversation.cancel();
		socket.emit({ error: { message: 'refused' }, type: 'error' });

		expect(onError).toHaveBeenCalledWith(new RealtimeError('refused'));
		expect(conversation.busy).toBe(false);

		conversation.append(Int16Array.from([1]));
		conversation.endTurn();
		socket.emit({ type: 'response.created' });
		socket.emit({ delta: 'Hi', type: 'response.output_text.delta' });
		expect(onText).toHaveBeenCalledWith('Hi');
	});

	it('fails to connect with the reason of the server', async () => {
		const conversation = new RealtimeConversation(context, { sampleRate: 16_000, voice: 'x' });
		const connected = conversation.connect();

		FakeWebSocket.last.emit(session(null, 'session.created'));
		FakeWebSocket.last.emit({ error: { message: 'unknown voice "x"' }, type: 'error' });

		await expect(connected).rejects.toThrow('unknown voice "x"');
		expect(FakeWebSocket.last.closed).toBe(true);
	});

	it('is unsupported when the socket is refused or the model does not speak', async () => {
		const refused = new RealtimeConversation(context, { sampleRate: 16_000 }).connect();

		FakeWebSocket.last.drop();
		await expect(refused).rejects.toBeInstanceOf(RealtimeUnsupportedError);

		const mute = new RealtimeConversation(context, { sampleRate: 16_000 }).connect();

		FakeWebSocket.last.emit({ session: { audio: { input: {} } }, type: 'session.updated' });
		await expect(mute).rejects.toBeInstanceOf(RealtimeUnsupportedError);
	});

	it('gives up on a server that does not start the session', async () => {
		vi.useFakeTimers();

		const connected = new RealtimeConversation(context, {
			connectTimeoutMs: 100,
			sampleRate: 16_000
		}).connect();
		const failed = expect(connected).rejects.toThrow('did not start in time');

		await vi.advanceTimersByTimeAsync(100);
		await failed;
	});

	it('ends with the last word of the server', async () => {
		const onClose = vi.fn();
		const { conversation, socket } = await open({ onClose }, TWO_WAY);

		socket.emit({ error: { message: 'the context is full' }, type: 'error' });
		socket.drop(1000);

		expect(onClose).toHaveBeenCalledWith(new RealtimeError('the context is full'));
		conversation.append(Int16Array.from([1]));
		expect(socket.sentTypes).toEqual(['session.update']);
	});

	it('says nothing when closed by the client', async () => {
		const onClose = vi.fn();
		const { conversation, socket } = await open({ onClose });

		conversation.close();

		expect(socket.closed).toBe(true);
		expect(onClose).not.toHaveBeenCalled();
	});
});
