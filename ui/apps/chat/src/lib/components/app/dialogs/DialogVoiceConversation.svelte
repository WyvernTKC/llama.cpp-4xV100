<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { LiveConversation } from '@ggml-org/llama-voice/svelte';
	import { ChatVoiceConversation } from '#lib/components/app/chat/index.ts';
	import { VOICE_CONVERSATION_ID, VOICE_CONVERSATION_TEXT as TEXT } from '#lib/constants/index.ts';
	import { ToolCallType } from '#lib/enums/index.ts';
	import { VoiceService } from '#lib/services/index.ts';
	import {
		agenticStore,
		chatStore,
		conversationsStore,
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

	let conversationId = $derived(conversationsStore.activeConversation?.id ?? VOICE_CONVERSATION_ID);

	// bumped by every start and stop, so a start still picking the microphone can tell it was dropped
	let run = 0;

	async function start() {
		const current = ++run;

		// a reply being read aloud would be heard as the user
		speechStore.stop();

		const model = modelsStore.activeModelId;
		const { preferences } = conversationsStore;
		const toolPolicy = {
			disabledToolCategories: preferences.getDisabledToolCategories(),
			disabledTools: preferences.getDisabledTools()
		};
		const [systemPrompt, tools] = await Promise.all([
			chatStore.activeSystemPrompt(),
			agenticStore.voiceTools(toolPolicy)
		]);
		const options = await VoiceService.conversationOptions(settingsStore.config, {
			isRouter: serverStore.isRouterMode,
			model,
			systemPrompt,
			tools,
			voice: voiceStore.conversationVoice
		});

		if (current !== run) return;

		await conversation.start({
			...options,
			onToolCall: ({ arguments: args, id, name }, signal) =>
				agenticStore.runVoiceTool({
					conversationId,
					model: model ?? '',
					signal,
					toolCall: { function: { arguments: args, name }, id, type: ToolCallType.FUNCTION },
					toolPolicy
				})
		});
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
			onPermission={(decision) => agenticStore.resolvePermission(conversationId, decision)}
			onRestart={() => void start()}
			onVoiceChange={changeVoice}
			permission={agenticStore.getPendingPermissionRequest(conversationId)}
			replies={conversation.replies}
			state={conversation.state}
			toolUses={conversation.toolUses}
			twoWay={conversation.twoWay}
			userSpeaking={conversation.userSpeaking}
			voice={voiceStore.conversationVoice}
			voices={voiceStore.conversationVoices}
		/>
	</Dialog.Content>
</Dialog.Root>
