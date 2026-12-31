// Guards the voice conversation in the chat form: only a model whose props say it can hold
// one gets the button, a page that can't hold one says why, the voices come from the model,
// and the dialog opens a conversation and lets go of the microphone when it closes.

import { modelServerProps, seedStores } from '../stories/chat/form/fixtures';
import ChatFormTestWrapper from './components/ChatFormTestWrapper.svelte';
import { VOICE_MICROPHONE_DEFAULT, VoiceConversationState } from '@ggml-org/llama-voice';
import { ChatVoiceConversation } from '#lib/components/app/chat/index.ts';
import { SETTINGS_KEYS, VOICE_CONVERSATION_TEXT as TEXT } from '#lib/constants/index.ts';
import { ServerRole } from '#lib/enums/index.ts';
import { VoiceService } from '#lib/services/voice.service.ts';
import { settingsStore, voiceStore } from '#lib/stores/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

let restore: (() => void) | undefined;

const conversationButton = () => page.getByRole('button', { name: TEXT.TITLE });

function seed(props: Partial<ApiLlamaCppServerProps>, config: Record<string, unknown> = {}) {
	restore = seedStores({
		config: { [SETTINGS_KEYS.VOICE_MICROPHONE]: VOICE_MICROPHONE_DEFAULT, ...config },
		serverProps: modelServerProps(props),
		serverRole: ServerRole.MODEL
	});
}

/** A microphone of silence, whose track tells whether it was let go. */
function silentMicrophone(): MediaStream {
	const context = new AudioContext();

	return context.createMediaStreamDestination().stream;
}

/** The server's side of the socket: takes the session and answers as a two-way model. */
class TwoWayServerSocket {
	closed = false;
	static last: TwoWayServerSocket;
	onclose: ((event: { code: number }) => void) | null = null;
	onmessage: ((event: { data: string }) => void) | null = null;
	sent: { session?: { audio?: { output?: { voice?: string } } }; type: string }[] = [];

	close() {
		this.closed = true;
	}

	constructor(public url: string) {
		TwoWayServerSocket.last = this;
		setTimeout(() => this.emit({ type: 'session.created' }));
	}

	emit(event: Record<string, unknown>) {
		this.onmessage?.({ data: JSON.stringify(event) });
	}

	send(data: string) {
		const event = JSON.parse(data);

		this.sent.push(event);

		if (event.type !== 'session.update') return;

		this.emit({
			session: {
				audio: {
					input: { turn_detection: { type: 'semantic_vad' } },
					output: { format: { rate: 24_000 } }
				}
			},
			type: 'session.updated'
		});
	}
}

afterEach(() => {
	restore?.();
	restore = undefined;
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

describe('the voice conversation button', () => {
	it('is there only for a model that can hold a conversation', async () => {
		seed({ modalities: { audio: true, video: false, vision: false } });
		render(ChatFormTestWrapper, {});
		await expect.element(page.getByRole('textbox')).toBeVisible();
		expect(conversationButton().elements()).toHaveLength(0);

		restore?.();
		seed({ voice_conversation: true });
		await expect.element(conversationButton().last()).toBeVisible();
	});

	it('says why a server with an API key gets none', async () => {
		seed({ voice_conversation: true }, { [SETTINGS_KEYS.API_KEY]: 'key' });
		render(ChatFormTestWrapper, {});

		await expect
			.element(page.getByRole('button', { name: `${TEXT.TITLE}: ${TEXT.BEHIND_KEY}` }).last())
			.toBeEnabled();
	});
});

describe('voiceStore, the voice of conversations', () => {
	it('takes the picked voice when the model has it, else the default', () => {
		seed({ voice_conversation: true, voices: ['default', 'anna', 'ben'] });
		expect(voiceStore.conversationVoices).toEqual(['anna', 'ben']);
		expect(voiceStore.conversationVoice).toBe('');

		restore?.();
		seed(
			{ voice_conversation: true, voices: ['anna', 'ben'] },
			{ [SETTINGS_KEYS.VOICE_CONVERSATION_VOICE]: 'ben' }
		);
		expect(voiceStore.conversationVoice).toBe('ben');

		restore?.();
		seed(
			{ voice_conversation: true, voices: ['carl'] },
			{ [SETTINGS_KEYS.VOICE_CONVERSATION_VOICE]: 'ben' }
		);
		expect(voiceStore.conversationVoice).toBe('');
	});
});

describe('VoiceService.conversationOptions', () => {
	it('names the model for a router only, and leaves the processing to the engine', async () => {
		seed({}, { [SETTINGS_KEYS.VOICE_NOISE_SUPPRESSION]: false });

		const options = (isRouter: boolean) =>
			VoiceService.conversationOptions(settingsStore.config, {
				isRouter,
				model: 'org/talking-model',
				voice: ''
			});

		expect(await options(true)).toMatchObject({
			capture: {},
			model: 'org/talking-model',
			voice: undefined
		});
		expect((await options(true)).capture).not.toHaveProperty('constraints');
		expect((await options(false)).model).toBeUndefined();
	});
});

describe('DialogVoiceConversation', () => {
	let stream: MediaStream;

	beforeEach(() => {
		stream = silentMicrophone();
		vi.spyOn(navigator.mediaDevices, 'getUserMedia').mockResolvedValue(stream);
		vi.stubGlobal('WebSocket', TwoWayServerSocket);
		seed(
			{ voice_conversation: true, voices: ['anna', 'ben'] },
			{ [SETTINGS_KEYS.VOICE_CONVERSATION_VOICE]: 'ben' }
		);
		render(ChatFormTestWrapper, {});
	});

	it('talks in the picked voice with echo cancellation, and ends with the dialog', async () => {
		await userEvent.click(conversationButton().last());
		await expect.element(page.getByText('Listening')).toBeVisible();

		const socket = TwoWayServerSocket.last;

		expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledWith({
			audio: expect.objectContaining({ echoCancellation: true })
		});
		expect(socket.url).toMatch(/\/v1\/realtime$/);
		expect(socket.sent[0].session?.audio?.output?.voice).toBe('ben');
		await vi.waitFor(() =>
			expect(socket.sent.some(({ type }) => type === 'input_audio_buffer.append')).toBe(true)
		);

		socket.emit({ type: 'response.created' });
		socket.emit({ delta: 'Hello there.', type: 'response.output_text.delta' });
		await expect.element(page.getByText('there.')).toBeVisible();

		await userEvent.click(page.getByRole('button', { name: TEXT.MUTE }));
		expect(stream.getAudioTracks()[0].enabled).toBe(false);

		await userEvent.click(page.getByRole('button', { exact: true, name: TEXT.END }));
		await expect.poll(() => page.getByRole('dialog').elements()).toHaveLength(0);
		expect(socket.closed).toBe(true);
		expect(stream.getAudioTracks()[0].readyState).toBe('ended');
	});

	it('says why the server ended it, and starts again', async () => {
		await userEvent.click(conversationButton().last());
		await expect.element(page.getByText('Listening')).toBeVisible();

		const first = TwoWayServerSocket.last;

		first.emit({ error: { message: 'the context is full' }, type: 'error' });
		first.onclose?.({ code: 1000 });
		await expect.element(page.getByRole('alert')).toHaveTextContent('the context is full');

		vi.mocked(navigator.mediaDevices.getUserMedia).mockResolvedValue(silentMicrophone());
		await userEvent.click(page.getByRole('button', { name: TEXT.RESTART }));
		await expect.element(page.getByText('Listening')).toBeVisible();
		expect(TwoWayServerSocket.last).not.toBe(first);
		expect(page.getByRole('alert').elements()).toHaveLength(0);
	});
});

describe('ChatVoiceConversation', () => {
	const handlers = () => ({
		onEnd: vi.fn(),
		onEndTurn: vi.fn(),
		onInterrupt: vi.fn(),
		onMutedChange: vi.fn(),
		onRestart: vi.fn(),
		onVoiceChange: vi.fn()
	});
	const base = { levels: [], replies: [], state: VoiceConversationState.LISTENING };

	it('offers to stop a reply while there is one', async () => {
		const on = handlers();

		render(ChatVoiceConversation, { ...base, ...on, state: VoiceConversationState.SPEAKING });
		await userEvent.click(page.getByRole('button', { name: TEXT.INTERRUPT }));
		expect(on.onInterrupt).toHaveBeenCalledOnce();
	});

	it('lets the user end a turn only where the model does not take turns by itself', async () => {
		const on = handlers();
		const { rerender } = render(ChatVoiceConversation, { ...base, ...on, userSpeaking: true });

		await userEvent.click(page.getByRole('button', { name: TEXT.END_TURN }));
		expect(on.onEndTurn).toHaveBeenCalledOnce();

		await rerender({ twoWay: true });
		expect(page.getByRole('button', { name: TEXT.END_TURN }).elements()).toHaveLength(0);
	});

	it('shows no voice picker for a model without named voices', async () => {
		const { rerender } = render(ChatVoiceConversation, { ...base, ...handlers() });

		expect(page.getByLabelText(TEXT.VOICE, { exact: true }).elements()).toHaveLength(0);
		await rerender({ voice: 'ben', voices: ['anna', 'ben'] });
		await expect.element(page.getByLabelText(TEXT.VOICE, { exact: true })).toHaveTextContent('ben');
	});
});
