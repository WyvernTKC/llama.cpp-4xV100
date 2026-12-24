<script lang="ts">
	// decide: the answers with their probabilities. One item shows every
	// question in full; of several, each is a row with its answers that opens
	// to the same view.

	import DecideAnswerBars from './DecideAnswerBars.svelte';
	import ToolCallBlock from './ToolCallBlock.svelte';
	import { formatToolCallLine } from '@ggml-org/llama-harness';
	import { ChevronDown, ChevronRight, TriangleAlert, XCircle } from '@lucide/svelte';
	import type { AgenticSection } from '#lib/types/index.ts';
	import {
		type DecideItemResult,
		type DecideQuestion,
		normalizeDecideArgs,
		parseDecideResult
	} from '#lib/utils/index.ts';
	import { SvelteSet } from 'svelte/reactivity';

	interface Props {
		section: AgenticSection;
		open: boolean;
		isStreaming: boolean;
		onToggle?: () => void;
	}

	let { isStreaming, onToggle, open, section }: Props = $props();

	const questions = $derived.by((): DecideQuestion[] => {
		try {
			const args = normalizeDecideArgs(JSON.parse(section.toolArgs ?? ''));

			return 'error' in args ? [] : args.questions;
		} catch {
			// still streaming
			return [];
		}
	});

	const result = $derived(parseDecideResult(section.toolResult));
	const meta = $derived({
		errorMessage: section.toolResult && !result ? section.toolResult : undefined
	});

	// what the row says before it is opened: the answer when there is one, else how many items
	const summary = $derived.by(() => {
		if (!result) return '';

		if (result.results.length > 1) return `${result.results.length} items`;

		return questions
			.map((q) => result.results[0]?.answers?.[q.id]?.answer)
			.filter(Boolean)
			.join(', ');
	});

	const openItems = new SvelteSet<number>();

	function toggleItem(index: number) {
		if (!openItems.delete(index)) openItems.add(index);
	}

	const hasLowCoverage = (item: DecideItemResult) =>
		Object.values(item.answers ?? {}).some((answer) => answer.coverage !== undefined);
</script>

{#snippet answers(item: DecideItemResult)}
	<div class="flex flex-col gap-4">
		{#each questions as question (question.id)}
			{@const answer = item.answers?.[question.id]}

			{#if answer}
				<DecideAnswerBars {answer} {question} />
			{/if}
		{/each}
	</div>
{/snippet}

{#snippet failure(message: string)}
	<div class="flex items-start gap-2 rounded bg-surface-danger p-2 text-caption text-fg-danger">
		<XCircle class="mt-0.5 size-icon-xs shrink-0" />

		<span class="min-w-0 break-words">{message}</span>
	</div>
{/snippet}

<ToolCallBlock {isStreaming} {meta} {onToggle} {open} {section}>
	{#snippet titleSnippet(phrase)}
		{formatToolCallLine(phrase)}

		{#if summary}
			<span class="text-muted-foreground">({summary})</span>
		{/if}
	{/snippet}

	{#snippet children(_meta, ctx)}
		{#if meta.errorMessage}
			{@render failure(meta.errorMessage)}
		{:else if result && result.results.length === 1}
			{@render answers(result.results[0])}
		{:else if result}
			<ul class="flex max-h-96 flex-col overflow-auto">
				{#each result.results as item, i (i)}
					{@const isOpen = openItems.has(i)}

					<li class="py-1">
						<button
							aria-expanded={isOpen}
							class="flex w-full items-start gap-2 text-left text-body-sm"
							onclick={() => toggleItem(i)}
							type="button"
						>
							{#if isOpen}
								<ChevronDown class="mt-1 size-icon-xs shrink-0 text-muted-foreground" />
							{:else}
								<ChevronRight class="mt-1 size-icon-xs shrink-0 text-muted-foreground" />
							{/if}

							<span class="min-w-0 flex-1 truncate text-foreground/90" title={item.item}>
								{item.item}
							</span>

							{#if hasLowCoverage(item)}
								<TriangleAlert
									aria-label="Unreliable answer"
									class="mt-1 size-icon-xs shrink-0 text-fg-warning"
								/>
							{/if}

							<span class="max-w-1/2 shrink-0 text-right text-muted-foreground">
								{#if item.error}
									<span class="text-fg-danger">failed</span>
								{:else}
									{questions
										.map((q) => item.answers?.[q.id]?.answer)
										.filter(Boolean)
										.join(', ')}
								{/if}
							</span>
						</button>

						{#if isOpen}
							<div class="mt-2 mb-3 ml-5">
								{#if item.error}
									{@render failure(item.error)}
								{:else}
									{@render answers(item)}
								{/if}
							</div>
						{/if}
					</li>
				{/each}
			</ul>

			{#if result.total_items > result.results.length}
				<div class="mt-2 text-caption text-muted-foreground">
					{result.results.length} of {result.total_items} items
				</div>
			{/if}
		{:else if ctx.isPending || ctx.isStreamingCall}
			<ul class="flex flex-col gap-1 text-body-sm text-muted-foreground">
				{#each questions as question (question.id)}
					<li>{question.question}</li>
				{:else}
					<li>Waiting for the questions...</li>
				{/each}
			</ul>
		{/if}
	{/snippet}
</ToolCallBlock>
