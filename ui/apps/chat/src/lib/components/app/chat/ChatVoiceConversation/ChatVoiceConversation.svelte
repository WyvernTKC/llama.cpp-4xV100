<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { VoiceSpokenText, VoiceWaveformLive } from '@ggml-org/llama-ui/voice';
	import { VoiceConversationState, type VoiceReply } from '@ggml-org/llama-voice';
	import { Mic, MicOff, PhoneOff, Square } from '@lucide/svelte';
	import {
		VOICE_CONVERSATION_STATUS,
		VOICE_CONVERSATION_TEXT as TEXT,
		VOICE_CONVERSATION_VOICE_DEFAULT
	} from '#lib/constants/index.ts';

	interface Props {
		/** Why the conversation did not start or ended, or what the server refused last. */
		error?: string | null;
		/** Input levels, 0..1, newest last. */
		levels: number[];
		muted?: boolean;
		replies: VoiceReply[];
		state: VoiceConversationState;
		/** The model takes turns by itself, so the user never has to end one. */
		twoWay?: boolean;
		userSpeaking?: boolean;
		voice?: string;
		voices?: string[];
		onEnd: () => void;
		onEndTurn: () => void;
		onInterrupt: () => void;
		onMutedChange: (muted: boolean) => void;
		onRestart: () => void;
		onVoiceChange: (voice: string) => void;
	}

	let {
		error = null,
		levels,
		muted = false,
		onEnd,
		onEndTurn,
		onInterrupt,
		onMutedChange,
		onRestart,
		onVoiceChange,
		replies,
		state: conversationState,
		twoWay = false,
		userSpeaking = false,
		voice = VOICE_CONVERSATION_VOICE_DEFAULT,
		voices = []
	}: Props = $props();

	let repliesRef = $state<HTMLElement | null>(null);

	let ended = $derived(conversationState === VoiceConversationState.CLOSED);
	let speaking = $derived(conversationState === VoiceConversationState.SPEAKING);
	let thinking = $derived(conversationState === VoiceConversationState.THINKING);
	// the microphone stays on through a reply, so the user can talk over it
	let hearing = $derived(
		!muted && (conversationState === VoiceConversationState.LISTENING || speaking || thinking)
	);
	let status = $derived(
		muted && conversationState === VoiceConversationState.LISTENING
			? TEXT.MUTED
			: VOICE_CONVERSATION_STATUS[conversationState]
	);
	let voiceLabel = $derived(voice || TEXT.DEFAULT_VOICE);

	// the newest words stay in view
	$effect(() => {
		void replies;
		repliesRef?.scrollTo({ top: repliesRef.scrollHeight });
	});
</script>

<div class="flex min-h-0 flex-1 flex-col gap-4">
	<!-- what is said aloud: a screen reader would talk over it, so it is no live region -->
	<div
		bind:this={repliesRef}
		class="flex min-h-40 flex-1 flex-col gap-3 overflow-y-auto text-body wrap-anywhere md:max-h-[50vh]"
		data-slot="voice-conversation-replies"
	>
		{#each replies as reply (reply.id)}
			<p><VoiceSpokenText spoken={reply.spoken} text={reply.text} /></p>
		{:else}
			<p class="m-auto text-center text-body-sm text-muted-foreground">{TEXT.EMPTY}</p>
		{/each}
	</div>

	{#if error}
		<p class="text-body-sm text-destructive" role="alert">{error}</p>
	{/if}

	<div class="flex items-center gap-3">
		<span class="w-32 shrink-0 text-body-sm text-muted-foreground" role="status">{status}</span>

		<VoiceWaveformLive active={hearing} label={TEXT.MICROPHONE} {levels} />
	</div>

	<div class="flex flex-wrap items-center gap-2">
		{#if voices.length > 0}
			<Select.Root onValueChange={onVoiceChange} type="single" value={voice}>
				<Select.Trigger aria-label={TEXT.VOICE} class="max-w-48">
					<span class="truncate">{voiceLabel}</span>
				</Select.Trigger>

				<Select.Content>
					<Select.Group>
						<Select.GroupHeading>{TEXT.VOICE_RESTARTS}</Select.GroupHeading>

						<Select.Item label={TEXT.DEFAULT_VOICE} value={VOICE_CONVERSATION_VOICE_DEFAULT}>
							{TEXT.DEFAULT_VOICE}
						</Select.Item>

						{#each voices as name (name)}
							<Select.Item label={name} value={name}>{name}</Select.Item>
						{/each}
					</Select.Group>
				</Select.Content>
			</Select.Root>
		{/if}

		<div class="ml-auto flex items-center gap-2">
			{#if ended}
				<Button onclick={onRestart} type="button" variant="secondary">{TEXT.RESTART}</Button>
			{:else}
				{#if speaking || thinking}
					<Button
						aria-label={TEXT.INTERRUPT}
						onclick={onInterrupt}
						size="icon"
						title={TEXT.INTERRUPT}
						type="button"
						variant="secondary"
					>
						<Square class="fill-current" />
					</Button>
				{:else if userSpeaking && !twoWay}
					<Button onclick={onEndTurn} type="button" variant="secondary">{TEXT.END_TURN}</Button>
				{/if}

				<Button
					aria-label={muted ? TEXT.UNMUTE : TEXT.MUTE}
					aria-pressed={muted}
					onclick={() => onMutedChange(!muted)}
					size="icon"
					title={muted ? TEXT.UNMUTE : TEXT.MUTE}
					type="button"
					variant={muted ? 'default' : 'secondary'}
				>
					{#if muted}
						<MicOff />
					{:else}
						<Mic />
					{/if}
				</Button>
			{/if}

			<Button onclick={onEnd} type="button" variant="destructive">
				<PhoneOff />
				{TEXT.END}
			</Button>
		</div>
	</div>
</div>
