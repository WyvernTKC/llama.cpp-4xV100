// Guards the voice conversation: what of the microphone reaches the model in two-way
// sessions and in turns, when replies stop, how much of their text counts as heard, and
// that every end releases the microphone, the socket and the speakers.

import { type VoiceCapture } from '../src/capture.js';
import { VOICE_PLAYER } from '../src/constants.js';
import { VoiceConversation } from '../src/conversation.js';
import { VoiceConversationState } from '../src/enums.js';
import { RealtimeError } from '../src/errors.js';
import { base64ToPcm16, pcm16ToBase64 } from '../src/pcm.js';
import {
	type VoiceConversationOptions,
	type VoicePcmListener,
	type VoiceReply,
	type VoiceToolRunner,
	type VoiceToolUse
} from '../src/types.js';
import { FakeAudioContext } from './fakes/audio-context.js';
import { FakeWebSocket } from './fakes/web-socket.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const INPUT_RATE = 16_000;
const OUTPUT_RATE = 24_000;
const LEAD = VOICE_PLAYER.LEAD_MS / 1000;
// amplitudes of a constant signal: about -56 and -20 dBFS
const ROOM = 50;
const SPEECH = 3277;

function fakeCapture() {
	const pcm = new Set<VoicePcmListener>();
	const raw = {
		cancel: vi.fn(),
		onLevels: vi.fn(() => () => {}),
		onPcm: (listener: VoicePcmListener) => {
			pcm.add(listener);

			return () => pcm.delete(listener);
		},
		sampleRate: INPUT_RATE,
		setMuted: vi.fn(),
		start: vi.fn(async () => {})
	};

	return {
		capture: raw as unknown as VoiceCapture,
		/** Records one level for `ms`, in the 100 ms chunks of the capture. */
		hear: (amplitude: number, ms: number) => {
			for (let t = 0; t < ms; t += 100) {
				const chunk = new Int16Array(INPUT_RATE / 10).fill(amplitude);

				for (const listener of pcm) listener(chunk);
			}
		},
		raw
	};
}

const session = (twoWay: boolean, type: string) => ({
	session: {
		audio: {
			input: { turn_detection: twoWay ? { type: 'semantic_vad' } : null },
			output: { format: { rate: OUTPUT_RATE } }
		}
	},
	type
});

async function start(twoWay: boolean, options: Partial<VoiceConversationOptions> = {}) {
	const { capture, hear, raw } = fakeCapture();
	const states: VoiceConversationState[] = [];
	const replies = new Map<number, VoiceReply>();
	const conversation = new VoiceConversation({
		capture,
		context: { resolveUrl: (path) => new URL(path, 'http://localhost/').toString() },
		onReply: (reply) => replies.set(reply.id, reply),
		onState: (state) => states.push(state),
		...options
	});
	const started = conversation.start();

	await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));

	const socket = FakeWebSocket.last;

	socket.emit(session(twoWay, 'session.created'));
	socket.emit(session(twoWay, 'session.updated'));
	await started;
	socket.sent = [];

	return {
		conversation,
		hear,
		raw,
		replies,
		/** A piece of the reply: its text, then `ms` of audio. */
		say: (text: string, ms: number) => {
			socket.emit({ delta: text, type: 'response.output_text.delta' });
			socket.emit({
				delta: pcm16ToBase64(new Int16Array((OUTPUT_RATE * ms) / 1000)),
				type: 'response.output_audio.delta'
			});
		},
		/** Length of the audio sent so far. */
		sentMs: () =>
			socket.sent
				.filter(({ type }) => type === 'input_audio_buffer.append')
				.reduce((ms, { audio }) => ms + base64ToPcm16(audio as string).length / 16, 0),
		socket,
		speakers: FakeAudioContext.instances.at(-1)!,
		states
	};
}

beforeEach(() => {
	vi.stubGlobal('AudioContext', FakeAudioContext);
	vi.stubGlobal('WebSocket', FakeWebSocket);
});

afterEach(() => {
	FakeAudioContext.instances = [];
	FakeWebSocket.instances = [];
	vi.unstubAllGlobals();
});

describe('VoiceConversation, two-way', () => {
	it('sends all the audio, silence included, and never ends a turn', async () => {
		const { conversation, hear, sentMs, socket } = await start(true);

		hear(ROOM, 500);
		hear(SPEECH, 500);
		hear(ROOM, 1500);
		conversation.endTurn();

		expect(conversation.twoWay).toBe(true);
		expect(sentMs()).toBe(2500);
		expect(new Set(socket.sentTypes)).toEqual(new Set(['input_audio_buffer.append']));
	});

	it('plays the reply at the rate of the model and follows it in the text', async () => {
		const { hear, replies, say, socket, speakers, states } = await start(true);

		expect(speakers.sampleRate).toBe(OUTPUT_RATE);
		socket.emit({ type: 'response.created' });
		say(' Hello', 1000);
		say(' there.', 1000);
		expect(replies.get(1)).toEqual({ id: 1, spoken: 0, text: 'Hello there.' });

		speakers.advance(0.7);
		hear(ROOM, 100);
		expect(replies.get(1)?.spoken).toBe('Hello'.length);

		socket.emit({ type: 'response.done' });
		speakers.advance(2);
		expect(replies.get(1)?.spoken).toBe('Hello there.'.length);
		expect(states).toEqual([
			VoiceConversationState.CONNECTING,
			VoiceConversationState.LISTENING,
			VoiceConversationState.SPEAKING,
			VoiceConversationState.LISTENING
		]);
	});

	it('plays the reply to its end when nobody talks over it', async () => {
		const { hear, say, socket, speakers } = await start(true);

		hear(ROOM, 500);
		socket.emit({ type: 'response.created' });
		say('Hello', 1000);
		hear(ROOM, 500);
		socket.emit({ type: 'response.done' });

		expect(speakers.sources[0].endsAt).toBeCloseTo(LEAD + 1);
	});

	it('stops the reply when the model yields to the user', async () => {
		const { conversation, hear, replies, say, socket, speakers } = await start(true);

		hear(ROOM, 500);
		socket.emit({ type: 'response.created' });
		say('One', 1000);
		say(' two', 1000);
		speakers.advance(0.5);
		hear(SPEECH, 500);
		// the model decides whether the user interrupts
		expect(conversation.state).toBe(VoiceConversationState.SPEAKING);
		socket.emit({ type: 'response.done' });

		expect(conversation.state).toBe(VoiceConversationState.LISTENING);
		expect(speakers.sources.every(({ endsAt }) => endsAt < 0.6)).toBe(true);
		expect(replies.get(1)).toEqual({ id: 1, spoken: 'One'.length, text: 'One two' });
	});

	it('keeps the text of two replies apart while the first still plays', async () => {
		const { hear, replies, say, socket, speakers } = await start(true);

		socket.emit({ type: 'response.created' });
		say('First', 1000);
		socket.emit({ type: 'response.done' });
		socket.emit({ type: 'response.created' });
		say('Second', 1000);

		speakers.advance(0.5);
		hear(ROOM, 100);
		expect(replies.get(1)).toEqual({ id: 1, spoken: 5, text: 'First' });
		expect(replies.get(2)).toEqual({ id: 2, spoken: 0, text: 'Second' });
	});

	it('runs the tools of the model, tells how they went, and lets the reply play on', async () => {
		const uses: VoiceToolUse[] = [];
		const onToolCall = vi
			.fn<VoiceToolRunner>()
			.mockResolvedValueOnce('light rain')
			.mockRejectedValueOnce(new Error('denied'));
		const { hear, say, socket, speakers } = await start(true, {
			onToolCall,
			onToolUse: (use) => uses.push(use)
		});
		const call = (id: string) => {
			socket.emit({ type: 'response.created' });
			socket.emit({
				item: {
					arguments: '{}',
					call_id: id,
					name: 'weather',
					status: 'completed',
					type: 'function_call'
				},
				type: 'response.output_item.done'
			});
			socket.emit({ type: 'response.done' });
		};

		hear(ROOM, 500);
		socket.emit({ type: 'response.created' });
		say('Let me check.', 1000);
		socket.emit({ type: 'response.done' });
		hear(SPEECH, 500);
		// the user talks, but a response that only calls a tool is no reply to stop
		call('a');
		expect(speakers.sources[0].endsAt).toBeCloseTo(LEAD + 1);
		await vi.waitFor(() => expect(uses).toHaveLength(2));
		call('b');
		await vi.waitFor(() => expect(uses).toHaveLength(4));

		expect(uses.map(({ id, replyId, result }) => [id, replyId, result])).toEqual([
			['a', 1, null],
			['a', 1, 'light rain'],
			['b', 1, null],
			['b', 1, 'Error: denied']
		]);
	});

	it('interrupt() cancels the response and drops the rest of its audio', async () => {
		const { conversation, say, socket, speakers } = await start(true);

		socket.emit({ type: 'response.created' });
		say('One', 1000);
		conversation.interrupt();
		say(' two', 1000);

		expect(socket.sentTypes).toEqual(['response.cancel']);
		expect(speakers.sources).toHaveLength(1);
		expect(conversation.state).toBe(VoiceConversationState.LISTENING);
	});
});

describe('VoiceConversation, in turns', () => {
	it('sends the turn with what came just before it, and asks for the answer at the pause', async () => {
		const { conversation, hear, sentMs, socket } = await start(false);

		hear(ROOM, 2000);
		expect(socket.sent).toEqual([]);

		hear(SPEECH, 1000);
		expect(sentMs()).toBe(1600 - 100);
		hear(ROOM, 900);

		expect(sentMs()).toBe(1500 + 900);
		expect(socket.sentTypes.slice(-2)).toEqual(['input_audio_buffer.commit', 'response.create']);
		expect(conversation.state).toBe(VoiceConversationState.THINKING);

		hear(ROOM, 1000);
		expect(sentMs()).toBe(2400);
	});

	it('goes from thinking to speaking and back to listening', async () => {
		const { conversation, hear, say, socket, speakers } = await start(false);

		hear(ROOM, 500);
		hear(SPEECH, 500);
		hear(ROOM, 900);
		socket.emit({ type: 'response.created' });
		expect(conversation.state).toBe(VoiceConversationState.THINKING);
		say('Hi', 500);
		expect(conversation.state).toBe(VoiceConversationState.SPEAKING);
		socket.emit({ type: 'response.done' });
		speakers.advance(1);
		expect(conversation.state).toBe(VoiceConversationState.LISTENING);
	});

	it('stops the reply when the user talks over it', async () => {
		const { conversation, hear, say, socket, speakers } = await start(false);

		hear(ROOM, 500);
		hear(SPEECH, 500);
		hear(ROOM, 900);
		socket.emit({ type: 'response.created' });
		say('A long answer', 5000);
		socket.sent = [];
		hear(ROOM, 300);
		hear(SPEECH, 200);
		expect(conversation.state).toBe(VoiceConversationState.SPEAKING);
		hear(SPEECH, 100);

		expect(socket.sentTypes[0]).toBe('response.cancel');
		expect(speakers.sources.every(({ endsAt }) => endsAt < 0.1)).toBe(true);
		// before the server has confirmed the cancel, too
		expect(conversation.state).toBe(VoiceConversationState.LISTENING);
	});

	it('interrupt() goes back to listening while the answer is still to come', async () => {
		const { conversation, hear, socket } = await start(false);

		hear(ROOM, 500);
		hear(SPEECH, 500);
		hear(ROOM, 900);
		expect(conversation.state).toBe(VoiceConversationState.THINKING);
		conversation.interrupt();
		expect(conversation.state).toBe(VoiceConversationState.LISTENING);

		// the next turn waits for its own answer, not for the cancelled one
		hear(SPEECH, 500);
		hear(ROOM, 900);
		expect(conversation.state).toBe(VoiceConversationState.THINKING);
		socket.emit({ type: 'response.created' });
		socket.emit({ type: 'response.done' });
		expect(conversation.state).toBe(VoiceConversationState.THINKING);
	});

	it('ends the turn by hand, and when the microphone is muted', async () => {
		const { conversation, hear, raw, socket } = await start(false);

		conversation.endTurn();
		expect(socket.sent).toEqual([]);

		hear(ROOM, 500);
		hear(SPEECH, 500);
		conversation.endTurn();
		expect(socket.sentTypes.at(-1)).toBe('response.create');

		socket.emit({ type: 'response.created' });
		socket.emit({ type: 'response.done' });
		socket.sent = [];
		hear(SPEECH, 500);
		conversation.setMuted(true);
		expect(raw.setMuted).toHaveBeenCalledWith(true);
		expect(socket.sentTypes.at(-1)).toBe('response.create');

		// silence of a muted microphone is not the room: unmuted, the room is still no speech
		socket.sent = [];
		hear(0, 5000);
		conversation.setMuted(false);
		hear(ROOM, 1000);
		expect(socket.sent).toEqual([]);
	});
});

describe('VoiceConversation, its end', () => {
	it('releases everything on close', async () => {
		const { conversation, raw, socket, speakers, states } = await start(true);

		conversation.close();
		conversation.close();

		expect(raw.cancel).toHaveBeenCalledTimes(1);
		expect(socket.closed).toBe(true);
		expect(speakers.state).toBe('closed');
		expect(states.at(-1)).toBe(VoiceConversationState.CLOSED);
	});

	it('tells why the server ended it', async () => {
		const onEnd = vi.fn();
		const { conversation, raw, socket } = await start(true, { onEnd });

		socket.emit({ error: { message: 'the context is full' }, type: 'error' });
		expect(conversation.state).toBe(VoiceConversationState.LISTENING);
		socket.drop(1000);

		expect(onEnd).toHaveBeenCalledWith(new RealtimeError('the context is full'));
		expect(raw.cancel).toHaveBeenCalled();
		expect(conversation.state).toBe(VoiceConversationState.CLOSED);
	});

	it('lets go of the microphone when the server does not take the session', async () => {
		const { capture, raw } = fakeCapture();
		const conversation = new VoiceConversation({
			capture,
			context: { resolveUrl: () => 'http://localhost/v1/realtime' }
		});
		const failed = expect(conversation.start()).rejects.toThrow('unknown voice');

		await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
		FakeWebSocket.last.emit({ error: { message: 'unknown voice' }, type: 'error' });
		await failed;

		expect(raw.cancel).toHaveBeenCalled();
	});

	it('rejects a start that was closed meanwhile, and opens no socket for it', async () => {
		const { capture, raw } = fakeCapture();

		let allow = () => {};

		raw.start.mockReturnValue(new Promise<void>((resolve) => (allow = resolve)));

		const conversation = new VoiceConversation({
			capture,
			context: { resolveUrl: () => 'http://localhost/v1/realtime' }
		});
		const started = conversation.start();

		conversation.close();
		allow();

		await expect(started).rejects.toMatchObject({ name: 'AbortError' });
		expect(FakeWebSocket.instances).toHaveLength(0);
	});
});
