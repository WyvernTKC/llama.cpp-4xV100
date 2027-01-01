import { VOICE_LEVELS_LENGTH } from '../constants.js';
import { VoiceConversation } from '../conversation.js';
import { VoiceConversationState } from '../enums.js';
import type { VoiceConversationOptions, VoiceReply, VoiceToolUse } from '../types.js';

/**
 * Reactive voice conversation for components: `state`, `replies`, `toolUses`, `levels`, `muted`,
 * `twoWay`, `userSpeaking` and `error` are runes that follow the running conversation.
 */
export class LiveConversation {
	/** Why the conversation did not start or ended by itself, or what the server refused last */
	error = $state.raw<Error | null>(null);
	/** Level history of the microphone, 0..1, newest last */
	levels = $state.raw<number[]>(new Array(VOICE_LEVELS_LENGTH).fill(0));
	muted = $state(false);
	/** What the model said, oldest first */
	replies = $state.raw<VoiceReply[]>([]);
	state = $state<VoiceConversationState>(VoiceConversationState.IDLE);
	/** The model's tool calls, oldest first */
	toolUses = $state.raw<VoiceToolUse[]>([]);
	/** Whether the model takes turns by itself */
	twoWay = $state(false);
	userSpeaking = $state(false);

	private conversation: VoiceConversation | null = null;

	/** Whether a conversation is on or starting. */
	get active(): boolean {
		return (
			this.state !== VoiceConversationState.IDLE && this.state !== VoiceConversationState.CLOSED
		);
	}

	/** Ends the conversation; what was said stays to be read. */
	close(): void {
		this.conversation?.close();
		this.conversation = null;
	}

	endTurn(): void {
		this.conversation?.endTurn();
	}

	interrupt(): void {
		this.conversation?.interrupt();
	}

	setMuted(muted: boolean): void {
		this.muted = muted;
		this.conversation?.setMuted(muted);
	}

	/**
	 * Starts a conversation, ending one that is on; the callbacks in `options` still run.
	 * Resolves once the model listens, or once `error` says why it does not.
	 */
	async start(options: VoiceConversationOptions): Promise<void> {
		this.close();
		this.error = null;
		this.replies = [];
		this.toolUses = [];
		this.twoWay = false;
		this.userSpeaking = false;

		const conversation = new VoiceConversation({
			...options,
			onEnd: (error) => {
				this.error = error;
				options.onEnd?.(error);
			},
			onError: (error) => {
				this.error = error;
				options.onError?.(error);
			},
			onLevels: (levels) => {
				this.levels = levels as number[];
				options.onLevels?.(levels);
			},
			onReply: (reply) => {
				this.replies = withEntry(this.replies, reply);
				options.onReply?.(reply);
			},
			onState: (state) => {
				this.state = state;
				options.onState?.(state);
			},
			onToolUse: (use) => {
				this.toolUses = withEntry(this.toolUses, use);
				options.onToolUse?.(use);
			},
			onUserSpeaking: (speaking) => {
				this.userSpeaking = speaking;
				options.onUserSpeaking?.(speaking);
			}
		});

		this.conversation = conversation;
		conversation.setMuted(this.muted);

		try {
			await conversation.start();
			this.twoWay = conversation.twoWay;
		} catch (error) {
			// closed meanwhile, maybe for the next conversation
			if (this.conversation === conversation) this.error = error as Error;
		}
	}
}

/** `entries` with `entry` in place of the one of its id, or at the end. */
function withEntry<T extends { id: unknown }>(entries: T[], entry: T): T[] {
	return entries.some(({ id }) => id === entry.id)
		? entries.map((known) => (known.id === entry.id ? entry : known))
		: [...entries, entry];
}
