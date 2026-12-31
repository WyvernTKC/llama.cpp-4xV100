<script lang="ts" module>
	import { demoLevel } from './fixtures';
	import { VoiceConversationState } from '@ggml-org/llama-voice';
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import { ChatVoiceConversation } from '#lib/components/app/index.ts';
	import StateGallery from '$llama-ui-stories/helpers/StateGallery.svelte';
	import StateGalleryItem from '$llama-ui-stories/helpers/StateGalleryItem.svelte';
	import { expect, fn, within } from 'storybook/test';

	// the inside of the voice conversation dialog, one state each
	const { Story } = defineMeta({
		component: ChatVoiceConversation,
		parameters: {
			layout: 'centered'
		},
		title: 'Llama Chat/Voice/ChatVoiceConversation'
	});

	const levels = Array.from({ length: 48 }, (_, index) => demoLevel(index / 20, 4));
	const first = 'Hello! What would you like to talk about?';
	const second = 'The lighthouse stood alone on the rocks, and its keeper knew every ship by name.';
	const handlers = {
		onEnd: fn(),
		onEndTurn: fn(),
		onInterrupt: fn(),
		onMutedChange: fn(),
		onRestart: fn(),
		onVoiceChange: fn()
	};
	const replies = [
		{ id: 1, spoken: first.length, text: first },
		{ id: 2, spoken: 32, text: second }
	];
	const voices = ['female', 'male'];
</script>

<Story
	asChild
	name="States"
	play={async ({ canvasElement }) => {
		const canvas = within(canvasElement);

		await expect(canvas.getByText('Connecting...')).toBeVisible();
		await expect(canvas.getByText('Microphone muted')).toBeVisible();
		await expect(canvas.getByRole('button', { name: 'Answer now' })).toBeVisible();
		await expect(canvas.getByRole('button', { name: 'Start again' })).toBeVisible();
	}}
>
	<StateGallery columns={2} width="60rem">
		<StateGalleryItem label="Connecting">
			<ChatVoiceConversation
				{...handlers}
				levels={[]}
				replies={[]}
				state={VoiceConversationState.CONNECTING}
				{voices}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Speaking" note="what was heard is bright; the microphone stays on">
			<ChatVoiceConversation
				{...handlers}
				{levels}
				{replies}
				state={VoiceConversationState.SPEAKING}
				twoWay
				voice="female"
				{voices}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Listening in turns" note="the user talks, and can end the turn">
			<ChatVoiceConversation
				{...handlers}
				{levels}
				replies={replies.slice(0, 1)}
				state={VoiceConversationState.LISTENING}
				userSpeaking
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Thinking" note="in turns, before the answer">
			<ChatVoiceConversation
				{...handlers}
				levels={[]}
				replies={replies.slice(0, 1)}
				state={VoiceConversationState.THINKING}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Muted">
			<ChatVoiceConversation
				{...handlers}
				levels={[]}
				muted
				replies={replies.slice(0, 1)}
				state={VoiceConversationState.LISTENING}
				twoWay
				{voices}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Ended by the server">
			<ChatVoiceConversation
				{...handlers}
				error="The context is full."
				levels={[]}
				replies={replies.slice(0, 1)}
				state={VoiceConversationState.CLOSED}
				twoWay
				{voices}
			/>
		</StateGalleryItem>
	</StateGallery>
</Story>
