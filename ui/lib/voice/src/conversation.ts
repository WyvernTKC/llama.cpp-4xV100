import { VoiceCapture } from './capture.js';
import {
	VOICE_CONVERSATION_CONSTRAINTS,
	VOICE_DOM_ERROR,
	VOICE_ERROR_MESSAGE,
	VOICE_TURN
} from './constants.js';
import { VoiceConversationState } from './enums.js';
import { rms, rmsToDb } from './levels.js';
import { pcm16ToFloat } from './pcm.js';
import { PcmPlayer } from './player.js';
import { RealtimeConversation } from './realtime-conversation.js';
import { TurnDetector } from './turns.js';
import type { VoiceConversationOptions, VoiceReply, VoiceToolUse } from './types.js';

/** Where in the played audio a piece of a reply's text is said. */
interface TextMark {
	atMs: number;
	/** Length of the reply's text up to the end of the piece */
	length: number;
	reply: VoiceReply;
}

/**
 * A spoken conversation: the microphone streams to a RealtimeConversation, the replies play
 * as they arrive, and talking over a reply stops it. A two-way model gets every chunk and
 * takes turns by itself. For any other model a TurnDetector finds the user's turns: only
 * those are sent, and the pause after one asks for the answer. Tools the model calls run
 * meanwhile; a two-way model goes on listening and talking until their results are in.
 */
export class VoiceConversation {
	private readonly capture: VoiceCapture;
	private currentState: VoiceConversationState = VoiceConversationState.IDLE;
	private isMuted = false;
	private isTwoWay = false;
	private marks: TextMark[] = [];
	private readonly options: VoiceConversationOptions;
	private player: PcmPlayer | null = null;
	// the newest audio before a turn, sent with it
	private preRoll: Int16Array[] = [];
	private replies = 0;
	private reply: VoiceReply | null = null;
	private readonly server: RealtimeConversation;
	private readonly toolUses = new Map<string, VoiceToolUse>();
	private readonly turns = new TurnDetector();
	private readonly unsubscribers: (() => void)[] = [];

	get muted(): boolean {
		return this.isMuted;
	}

	get state(): VoiceConversationState {
		return this.currentState;
	}

	private get closed(): boolean {
		return this.currentState === VoiceConversationState.CLOSED;
	}

	/** Whether the model listens while it speaks and takes turns by itself; known once start() resolves. */
	get twoWay(): boolean {
		return this.isTwoWay;
	}

	/** Ends the conversation, one that is still starting too. */
	close(): void {
		if (this.closed) return;

		for (const unsubscribe of this.unsubscribers.splice(0)) unsubscribe();

		this.capture.cancel();
		this.server.close();
		this.marks = [];
		this.player?.close();
		this.setState(VoiceConversationState.CLOSED);
	}

	constructor(options: VoiceConversationOptions) {
		const { autoload, capture, context, instructions, model, onToolCall, tools, voice } = options;

		this.options = options;
		this.capture =
			capture && 'start' in capture
				? capture
				: new VoiceCapture({
						keep: false,
						...capture,
						constraints: { ...VOICE_CONVERSATION_CONSTRAINTS, ...capture?.constraints }
					});
		this.server = new RealtimeConversation(context, {
			autoload,
			instructions,
			model,
			onAudio: (samples) => this.player?.play(samples),
			onClose: (error) => {
				this.close();
				options.onEnd?.(error);
			},
			onError: (error) => {
				options.onError?.(error);
				this.followState();
			},
			onResponseEnd: () => this.handleResponseEnd(),
			onResponseStart: () => {
				this.reply = null;
				this.followState();
			},
			onText: (delta) => this.handleText(delta),
			onToolCall:
				onToolCall &&
				((call, signal) => {
					this.reportTool({ ...call, replyId: this.replies, result: null });

					return onToolCall(call, signal);
				}),
			onToolResult: (id, result) => this.reportTool({ ...this.toolUses.get(id)!, result }),
			sampleRate: this.capture.sampleRate,
			tools,
			voice
		});
	}

	/** Ends the user's turn now rather than at the pause; a two-way model needs no such end. */
	endTurn(): void {
		if (this.isTwoWay || !this.turns.speaking) return;

		this.turns.reset();
		this.options.onUserSpeaking?.(false);
		this.server.endTurn();
		this.followState();
	}

	/** Stops the reply: what is still to come and what has not been heard. */
	interrupt(): void {
		this.server.cancel();
		this.stopPlayback();
		this.followState();
	}

	/** Mutes the microphone. A turn that is on ends: the model has heard it already. */
	setMuted(muted: boolean): void {
		this.isMuted = muted;
		this.capture.setMuted(muted);

		if (muted) this.endTurn();
	}

	/**
	 * Asks for the microphone, then connects; resolves once the model listens.
	 * @throws VoiceCaptureError when the microphone does not start, RealtimeError when the
	 * server does not, and an AbortError when close() came first
	 */
	async start(): Promise<void> {
		if (this.currentState !== VoiceConversationState.IDLE)
			throw new Error(VOICE_ERROR_MESSAGE.conversationStarted);

		this.setState(VoiceConversationState.CONNECTING);

		if (this.options.onLevels)
			this.unsubscribers.push(this.capture.onLevels(this.options.onLevels));

		try {
			await this.capture.start();
			this.throwIfClosed();

			const session = await this.server.connect();

			this.throwIfClosed();
			this.isTwoWay = session.twoWay;
			this.player = new PcmPlayer({
				onPlaying: (playing) => this.handlePlaying(playing),
				sampleRate: session.outputRate
			});
			// from here on: what was said while connecting would put the model behind the user
			this.unsubscribers.push(this.capture.onPcm((chunk) => this.handleChunk(chunk)));
			this.followState();
		} catch (error) {
			const closed = this.closed;

			this.close();

			throw closed ? abortError() : error;
		}
	}

	private followState(): void {
		if (this.closed || !this.player) return;

		if (this.player.playing) this.setState(VoiceConversationState.SPEAKING);
		else if (this.server.busy && !this.isTwoWay) this.setState(VoiceConversationState.THINKING);
		else this.setState(VoiceConversationState.LISTENING);
	}

	private handleChunk(chunk: Int16Array): void {
		this.followSpoken();

		const ms = (chunk.length / this.capture.sampleRate) * 1000;
		// a muted microphone's silence says nothing about the room
		const changed =
			!this.isMuted &&
			this.turns.push(
				rmsToDb(rms(pcm16ToFloat(chunk))),
				ms,
				this.server.busy || this.player?.playing ? VOICE_TURN.INTERRUPT_MS : VOICE_TURN.START_MS
			);

		if (changed) this.options.onUserSpeaking?.(this.turns.speaking);

		if (this.isTwoWay) {
			this.server.append(chunk);

			return;
		}

		if (changed && this.turns.speaking) {
			this.interrupt();

			for (const earlier of this.preRoll.splice(0)) this.server.append(earlier);
		}

		if (this.turns.speaking) {
			this.server.append(chunk);
		} else if (changed) {
			this.server.append(chunk);
			this.server.endTurn();
			this.followState();
		} else {
			this.preRoll.push(chunk);

			if (this.preRoll.length * ms > VOICE_TURN.PRE_ROLL_MS) this.preRoll.shift();
		}
	}

	private handlePlaying(playing: boolean): void {
		if (!playing && !this.server.busy) this.finishSpoken();

		this.followState();
	}

	private handleResponseEnd(): void {
		// a two-way model that is talked over ends its turn, with up to a second of it unheard;
		// a response without a reply only called a tool
		if (this.isTwoWay && this.turns.speaking && this.reply) this.stopPlayback();
		else if (!this.player?.playing) this.finishSpoken();

		this.followState();
	}

	private handleText(delta: string): void {
		// models open a turn with the space that sets a word apart from the one before
		const text = this.reply ? delta : delta.trimStart();

		if (!text) return;

		this.reply ??= { id: ++this.replies, spoken: 0, text: '' };
		this.reply.text += text;
		this.marks.push({
			atMs: this.player?.queuedMs ?? 0,
			length: this.reply.text.length,
			reply: this.reply
		});
		this.report(this.reply);
	}

	/** The whole reply was heard, text after its last audio included. */
	private finishSpoken(): void {
		this.followSpoken(Infinity);
	}

	private followSpoken(playedMs = this.player?.playedMs ?? 0): void {
		while (this.marks.length > 0 && this.marks[0].atMs < playedMs) {
			const { length, reply } = this.marks.shift()!;

			reply.spoken = length;

			if (this.marks[0]?.reply !== reply || this.marks[0].atMs >= playedMs) this.report(reply);
		}
	}

	private report(reply: VoiceReply): void {
		this.options.onReply?.({ ...reply });
	}

	private reportTool(use: VoiceToolUse): void {
		this.toolUses.set(use.id, use);
		this.options.onToolUse?.(use);
	}

	private setState(state: VoiceConversationState): void {
		if (state === this.currentState) return;

		this.currentState = state;
		this.options.onState?.(state);
	}

	private stopPlayback(): void {
		this.followSpoken();
		this.marks = [];
		this.player?.stop();
	}

	private throwIfClosed(): void {
		if (this.closed) throw abortError();
	}
}

function abortError(): DOMException {
	return new DOMException(VOICE_ERROR_MESSAGE.conversationClosed, VOICE_DOM_ERROR.ABORT);
}
