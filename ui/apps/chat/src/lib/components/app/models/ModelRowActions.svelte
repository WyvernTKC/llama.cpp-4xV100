<!--
	The row's hover actions: the favorite's heart. The model's details are not among these actions -
	the row's right-click menu carries that, beside the load and unload the row's own control does.
	This fork has no dictation microphone here: its chat form keeps its own dictation.
-->
<script lang="ts">
	import { Heart, HeartOff } from '@lucide/svelte';
	import { ActionIcon } from '#lib/components/app/index.ts';
	import { modelsStore } from '#lib/stores/index.ts';
	import type { ModelOption } from '#lib/types/models.js';

	interface Props {
		isFav: boolean;
		option: ModelOption;
		/** Selector rows reveal the actions on hover, table rows keep them visible. */
		revealOnHover?: boolean;
		/** The heart, which belongs to the model rather than to one of its quants. */
		showFavorite?: boolean;
	}

	let { isFav, option, revealOnHover = true, showFavorite = true }: Props = $props();

	// the favorite heart stays visible, so the reveal applies to the other icons
	const revealClass =
		'pointer-events-none opacity-0 group-hover:pointer-events-auto group-hover:opacity-100 [@media(pointer:coarse)]:pointer-events-auto [@media(pointer:coarse)]:opacity-100';
</script>

<div
	class="flex items-center justify-center gap-1 max-md:gap-2.5"
	onclick={(event) => event.stopPropagation()}
	onkeydown={(event) => event.stopPropagation()}
	role="presentation"
>
	{#if showFavorite}
		{#if isFav}
			<span class="flex size-5 items-center justify-center">
				<span class="flex group-hover:hidden [@media(pointer:coarse)]:hidden">
					<ActionIcon
						class="size-icon-lg text-rose-500"
						icon={Heart}
						iconSize="size-icon-md"
						onclick={() => modelsStore.toggleFavorite(option.model)}
						tooltip="Remove from favorites"
						tooltipAsTitle
					/>
				</span>

				<span class="hidden group-hover:flex [@media(pointer:coarse)]:flex">
					<ActionIcon
						class="size-icon-lg hover:text-foreground"
						icon={HeartOff}
						iconSize="size-icon-md"
						onclick={() => modelsStore.toggleFavorite(option.model)}
						tooltip="Remove from favorites"
						tooltipAsTitle
					/>
				</span>
			</span>
		{:else}
			<span class={revealOnHover ? revealClass : ''}>
				<ActionIcon
					class="size-icon-lg hover:text-foreground"
					icon={Heart}
					iconSize="size-icon-md"
					onclick={() => modelsStore.toggleFavorite(option.model)}
					tooltip="Add to favorites"
					tooltipAsTitle
				/>
			</span>
		{/if}
	{/if}
</div>
