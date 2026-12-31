import {
	VOICE_ERROR_MESSAGE,
	VOICE_REALTIME_AUDIO_FORMAT,
	VOICE_REALTIME_EVENTS,
	VOICE_REALTIME_OUTPUT_MODALITIES,
	VOICE_REALTIME_SESSION_CONVERSATION,
	VOICE_REALTIME_TIMEOUTS
} from './constants.js';
import { RealtimeState, RealtimeUnsupportedReason } from './enums.js';
import { RealtimeError, RealtimeUnsupportedError } from './errors.js';
import { base64ToPcm16, pcm16ToBase64 } from './pcm.js';
import { realtimeUrl } from './realtime.js';
import type {
	RealtimeConversationOptions,
	RealtimeConversationSession,
	VoiceServerContext
} from './types.js';

/** A server event, only the fields this client reads. */
interface ConversationServerEvent {
	type?: string;
	delta?: unknown;
	error?: { message?: unknown };
	session?: {
		audio?: {
			input?: { turn_detection?: unknown };
			output?: { format?: { rate?: unknown } };
		};
	};
}

/**
 * A spoken conversation over llama-server's `/v1/realtime` socket. In a two-way session the
 * model hears everything given to `append`, silence included, and decides by itself when to
 * speak; otherwise it answers each time `endTurn` is called.
 */
export class RealtimeConversation {
	// responses asked for that have not started yet
	private asked = 0;
	// audio sent since the last turn ended: an empty commit is an error on the server
	private audioInTurn = false;
	private readonly context: VoiceServerContext;
	// the rest of a cancelled response is on its way still, and dropped
	private dropping = false;
	// the server's last word before it closes the socket
	private lastError: Error | null = null;
	private readonly options: RealtimeConversationOptions;
	private pendingConnect: {
		reject: (error: Error) => void;
		resolve: (session: RealtimeConversationSession) => void;
	} | null = null;
	private responding = false;
	private socket: WebSocket | null = null;
	private state: RealtimeState = RealtimeState.IDLE;
	private timer: ReturnType<typeof setTimeout> | null = null;

	/** Whether a response was asked for or is coming in, a cancelled one aside. */
	get busy(): boolean {
		return this.asked + (this.responding ? 1 : 0) > (this.dropping ? 1 : 0);
	}

	/** Streams a PCM16 mono chunk at `options.sampleRate`. */
	append(chunk: Int16Array): void {
		if (chunk.length === 0 || this.state !== RealtimeState.OPEN) return;

		this.audioInTurn = true;
		this.send({ audio: pcm16ToBase64(chunk), type: VOICE_REALTIME_EVENTS.APPEND });
	}

	/** Stops the response being generated; nothing more of it is reported but its end. */
	cancel(): void {
		if (!this.busy || this.dropping) return;

		this.dropping = true;
		this.send({ type: VOICE_REALTIME_EVENTS.RESPONSE_CANCEL });
	}

	/** Closes the socket; a pending connect rejects. */
	close(): void {
		this.end(new RealtimeError(VOICE_ERROR_MESSAGE.conversationClosed));
	}

	/**
	 * Opens the socket and resolves once the session has taken the options.
	 * @throws RealtimeError when the server refuses, and RealtimeUnsupportedError when the
	 * socket does not open
	 */
	connect(): Promise<RealtimeConversationSession> {
		const connected = new Promise<RealtimeConversationSession>((resolve, reject) => {
			this.pendingConnect = { reject, resolve };
		});

		this.state = RealtimeState.CONNECTING;

		try {
			const { autoload, model } = this.options;

			this.socket = new WebSocket(
				realtimeUrl(this.context, { autoload, conversation: true, model })
			);
		} catch (error) {
			this.end(
				new RealtimeUnsupportedError(
					VOICE_ERROR_MESSAGE.realtimeSocketFailed,
					RealtimeUnsupportedReason.CONNECTION,
					{ cause: error }
				)
			);

			return connected;
		}

		this.socket.onmessage = (event: MessageEvent) => this.handleMessage(event.data);
		this.socket.onclose = (event: CloseEvent) => this.handleClose(event);
		this.timer = setTimeout(
			() => this.end(new RealtimeError(VOICE_ERROR_MESSAGE.realtimeConnectTimeout)),
			this.options.connectTimeoutMs ?? VOICE_REALTIME_TIMEOUTS.CONNECT_MS
		);

		return connected;
	}

	constructor(context: VoiceServerContext, options: RealtimeConversationOptions) {
		this.context = context;
		this.options = options;
	}

	/** Ends the user's turn and asks for the answer; only where the model does not take turns by itself. */
	endTurn(): void {
		if (!this.audioInTurn || this.state !== RealtimeState.OPEN) return;

		this.audioInTurn = false;
		this.asked++;
		this.send({ type: VOICE_REALTIME_EVENTS.COMMIT });
		this.send({ type: VOICE_REALTIME_EVENTS.RESPONSE_CREATE });
	}

	private clearTimer(): void {
		if (this.timer !== null) clearTimeout(this.timer);

		this.timer = null;
	}

	/** Releases the socket and rejects a pending connect with `error`. */
	private end(error: Error): void {
		this.state = RealtimeState.CLOSED;
		this.clearTimer();
		this.asked = 0;
		this.responding = false;
		this.pendingConnect?.reject(error);
		this.pendingConnect = null;

		const socket = this.socket;

		this.socket = null;

		if (socket) {
			socket.onmessage = null;
			socket.onclose = null;
			socket.close();
		}
	}

	private handleClose(event: CloseEvent): void {
		// a refused upgrade (e.g. 401 from a server with an API key) closes before any session
		if (this.state === RealtimeState.CONNECTING) {
			this.end(
				new RealtimeUnsupportedError(
					VOICE_ERROR_MESSAGE.realtimeRefused(event.code),
					RealtimeUnsupportedReason.CONNECTION
				)
			);

			return;
		}

		const error = this.lastError ?? new RealtimeError(VOICE_ERROR_MESSAGE.conversationEnded);

		this.end(error);
		this.options.onClose?.(error);
	}

	private handleError(event: ConversationServerEvent): void {
		const error = new RealtimeError(
			typeof event.error?.message === 'string'
				? event.error.message
				: VOICE_ERROR_MESSAGE.conversationFailed
		);

		if (this.state === RealtimeState.CONNECTING) {
			this.end(error);

			return;
		}

		this.lastError = error;

		// a response that was refused does not start
		if (this.asked > 0 && !this.responding) {
			this.asked--;
			this.dropping = false;
		}

		this.options.onError?.(error);
	}

	private handleMessage(data: unknown): void {
		if (typeof data !== 'string') return;

		let event: ConversationServerEvent;

		try {
			event = JSON.parse(data);
		} catch {
			return;
		}

		if (event.type === VOICE_REALTIME_EVENTS.ERROR) {
			this.handleError(event);

			return;
		}

		this.lastError = null;

		switch (event.type) {
			case VOICE_REALTIME_EVENTS.SESSION_CREATED:
				this.sendOptions();

				break;
			case VOICE_REALTIME_EVENTS.SESSION_UPDATED:
				this.handleSession(event);

				break;
			case VOICE_REALTIME_EVENTS.RESPONSE_CREATED:
				this.asked = Math.max(0, this.asked - 1);
				this.responding = true;
				this.options.onResponseStart?.();

				break;
			case VOICE_REALTIME_EVENTS.TEXT_DELTA:
				if (!this.dropping && typeof event.delta === 'string' && event.delta)
					this.options.onText?.(event.delta);

				break;
			case VOICE_REALTIME_EVENTS.AUDIO_DELTA:
				if (!this.dropping && typeof event.delta === 'string')
					this.options.onAudio?.(base64ToPcm16(event.delta));

				break;
			case VOICE_REALTIME_EVENTS.RESPONSE_DONE:
				this.dropping = false;
				this.responding = false;
				this.options.onResponseEnd?.();

				break;
		}
	}

	private handleSession(event: ConversationServerEvent): void {
		if (this.state !== RealtimeState.CONNECTING) return;

		const audio = event.session?.audio;
		const outputRate = audio?.output?.format?.rate;

		if (typeof outputRate !== 'number') {
			this.end(
				new RealtimeUnsupportedError(
					VOICE_ERROR_MESSAGE.conversationUnsupported,
					RealtimeUnsupportedReason.MODEL
				)
			);

			return;
		}

		this.state = RealtimeState.OPEN;
		this.clearTimer();
		this.pendingConnect?.resolve({ outputRate, twoWay: Boolean(audio?.input?.turn_detection) });
		this.pendingConnect = null;
	}

	private send(event: object): void {
		this.socket?.send(JSON.stringify(event));
	}

	private sendOptions(): void {
		const { sampleRate, voice } = this.options;

		this.send({
			session: {
				audio: {
					input: { format: { rate: sampleRate, type: VOICE_REALTIME_AUDIO_FORMAT } },
					...(voice ? { output: { voice } } : {})
				},
				output_modalities: VOICE_REALTIME_OUTPUT_MODALITIES,
				type: VOICE_REALTIME_SESSION_CONVERSATION
			},
			type: VOICE_REALTIME_EVENTS.SESSION_UPDATE
		});
	}
}
