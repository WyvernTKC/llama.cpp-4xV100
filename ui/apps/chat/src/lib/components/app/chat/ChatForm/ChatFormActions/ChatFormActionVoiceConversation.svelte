<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { Headset } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT, VOICE_CONVERSATION_TEXT } from '#lib/constants/index.ts';

	interface Props {
		disabled?: boolean;
		/** Why no conversation can start here (no HTTPS, an API key...); a tap can still say it. */
		warning?: string | null;
		onVoiceConversationClick?: () => void;
	}

	let { disabled = false, onVoiceConversationClick, warning = null }: Props = $props();
</script>

<Tooltip.Root>
	<Tooltip.Trigger>
		<Button
			class={[
				'size-8 rounded-full p-0 max-md:size-9',
				warning && 'bg-surface-warning text-fg-warning hover:bg-surface-warning'
			]}
			{disabled}
			onclick={onVoiceConversationClick}
			type="button"
			variant={warning ? 'ghost' : 'secondary'}
		>
			<span class="sr-only">
				{VOICE_CONVERSATION_TEXT.TITLE}{warning ? `: ${warning}` : ''}
			</span>

			<Headset class={ICON_CLASS_DEFAULT} />
		</Button>
	</Tooltip.Trigger>

	<Tooltip.Content class="max-w-64">
		<p>{warning ?? VOICE_CONVERSATION_TEXT.TITLE}</p>
	</Tooltip.Content>
</Tooltip.Root>
