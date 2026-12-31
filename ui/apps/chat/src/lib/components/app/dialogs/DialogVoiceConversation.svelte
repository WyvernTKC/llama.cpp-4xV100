<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { LiveConversation } from '@ggml-org/llama-voice/svelte';
	import { ChatVoiceConversation } from '#lib/components/app/chat/index.ts';
	import { VOICE_CONVERSATION_TEXT as TEXT } from '#lib/constants/index.ts';
	import { VoiceService } from '#lib/services/index.ts';
	import {
		modelsStore,
		serverStore,
		settingsStore,
		speechStore,
		voiceStore
	} from '#lib/stores/index.ts';
	import { untrack } from 'svelte';

	interface Props {
		open: boolean;
	}

	let { open = $bindable() }: Props = $props();

	const conversation = new LiveConversation();

	// bumped by every start and stop, so a start still picking the microphone can tell it was dropped
	let run = 0;

	async function start() {
		const current = ++run;

		// a reply being read aloud would be heard as the user
		speechStore.stop();

		const options = await VoiceService.conversationOptions(settingsStore.config, {
			isRouter: serverStore.isRouterMode,
			model: modelsStore.activeModelId,
			voice: voiceStore.conversationVoice
		});

		if (current === run) await conversation.start(options);
	}

	function stop() {
		run++;
		conversation.close();
		conversation.setMuted(false);
	}

	function changeVoice(voice: string) {
		voiceStore.setConversationVoice(voice);
		conversation.close();
		void start();
	}

	$effect(() => {
		if (!open) return;

		untrack(() => void start());

		return stop;
	});
</script>

<Dialog.Root bind:open>
	<Dialog.Content
		class="flex flex-col md:w-xl"
		onInteractOutside={(event) => event.preventDefault()}
	>
		<Dialog.Header>
			<Dialog.Title>{TEXT.TITLE}</Dialog.Title>

			<Dialog.Description>{TEXT.DESCRIPTION}</Dialog.Description>
		</Dialog.Header>

		<ChatVoiceConversation
			error={conversation.error?.message}
			levels={conversation.levels}
			muted={conversation.muted}
			onEnd={() => (open = false)}
			onEndTurn={() => conversation.endTurn()}
			onInterrupt={() => conversation.interrupt()}
			onMutedChange={(muted) => conversation.setMuted(muted)}
			onRestart={() => void start()}
			onVoiceChange={changeVoice}
			replies={conversation.replies}
			state={conversation.state}
			twoWay={conversation.twoWay}
			userSpeaking={conversation.userSpeaking}
			voice={voiceStore.conversationVoice}
			voices={voiceStore.conversationVoices}
		/>
	</Dialog.Content>
</Dialog.Root>
